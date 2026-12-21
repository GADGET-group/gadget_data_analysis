import numpy as np
import os

def resolve_package_path(path:str):
    '''
    Relative paths are looked up in the gadget_analysis package first, and are otherwise
    left relative to the working directory.
    '''
    if not os.path.isabs(path):
        package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        candidate_path = os.path.join(package_root, path)
        if os.path.exists(candidate_path):
            return candidate_path
    return path

def load_ionization_fractions(ionization_file:str, use_smoothed:bool=True):
    '''
    Reads the IonizationFraction_smoothed column of an ionization file, or the unsmoothed
    IonizationFraction column if use_smoothed is False.
    returns energies in MeV (ascending), ionization fractions
    '''
    ionization_file = resolve_package_path(ionization_file)
    with open(ionization_file, 'r') as file:
        columns = [name.strip() for name in file.readline().split(',')]
    column = 'IonizationFraction_smoothed' if use_smoothed else 'IonizationFraction'
    if column not in columns:
        message = 'No %s column in ionization file %s (columns: %s)'%(column, ionization_file, columns)
        if use_smoothed:
            message += '; pass use_smoothed_ionization=False to use the unsmoothed values'
        raise ValueError(message)
    ionization_data = np.loadtxt(ionization_file, skiprows=1, delimiter=',', ndmin=2)
    ionization_data = ionization_data[np.argsort(ionization_data[:,0])]
    return ionization_data[:,0]/1000, ionization_data[:,columns.index(column)]

class SRIM_Table:
    def __init__(self, data_path:str, material_density:float, ionization_file=None, use_smoothed_ionization:bool=True):
        '''
        data_path: path to SRIM file
        material_density: Density of material in mg/cm^3
        ionization_file: Optional csv file with columns Energy(keV), IonizationFraction, IonizationFraction_smoothed.
                         Ionization fraction is assumed to be 1 if not provided. If provided,
                         get_energy_as_ionization raises a ValueError above the highest energy in the file.
        use_smoothed_ionization: Use the IonizationFraction_smoothed column of ionization_file (default),
                         rather than the unsmoothed IonizationFraction column
        '''
        data_path = resolve_package_path(data_path)

        # Initialize lists to store the data
        energy_MeV = [0]
        electronic_stopping_MeV_um = [0]  # Stopping power in MeV/(mg/cm^2)
        nuclear_stopping_MeV_um = [0]
        path_length_mm = [0]

        # The header length differs between SRIM versions (SRIM-2012 writes
        # "Density =" and repeats the "Ion =" line, which SRIM-2008 does not),
        # so the density line and the table are found by content, not line number.
        #unit conversions as (multiply, divide) so the values are exact as before
        energy_to_MeV = {'eV': (1, 1e6), 'keV': (1, 1e3), 'MeV': (1, 1), 'GeV': (1e3, 1)}
        length_to_mm = {'A': (1, 1e7), 'um': (1, 1e3), 'mm': (1, 1), 'm': (1e3, 1), 'km': (1e6, 1)}
        table_density = None
        in_table = False
        with open(data_path, 'r') as file:
            for line in file:
                stripped = line.strip()
                if table_density is None and 'Density' in line and 'g/cm3' in line:
                    #density at which calculation was done, g/cm^3 -> mg/cm^3
                    parts = line.split('=')[1].split()
                    table_density = float(parts[0])*1e3
                    continue
                if 'Stopping Units' in line and not in_table:
                    units = ''.join(line.split('=')[1].split())
                    if units != 'MeV/(mg/cm2)':
                        raise ValueError('SRIM file %s has stopping units %s, expected MeV/(mg/cm2)'%(data_path, units))
                    continue
                if not in_table:
                    #table starts after the dashed rule under the column headings
                    if stripped.startswith('-----------  ---'):
                        in_table = True
                    continue
                if stripped.startswith('---') or not stripped:
                    #closing rule: end of table
                    break
                parts = line.split()
                mult, div = energy_to_MeV[parts[1]]
                energy = float(parts[0])*mult/div
                # Stopping powers are in MeV/(mg/cm^2)
                elec = float(parts[2])
                nucl = float(parts[3])
                mult, div = length_to_mm[parts[5]]
                path = float(parts[4])*mult/div

                energy_MeV.append(energy)
                electronic_stopping_MeV_um.append(elec)
                nuclear_stopping_MeV_um.append(nucl)
                path_length_mm.append(path)
        if table_density is None:
            raise ValueError('No target density found in SRIM file %s'%data_path)
        if len(energy_MeV) == 1:
            raise ValueError('No stopping table found in SRIM file %s'%data_path)
        
        # Convert lists to NumPy arrays
        self.energy_MeV = np.array(energy_MeV)
        electronic_stopping_MeV_um = np.array(electronic_stopping_MeV_um)
        nuclear_stopping_MeV_um = np.array(nuclear_stopping_MeV_um)
        self.stopping_distance_mm = np.array(path_length_mm)/material_density*table_density
        self.stopping_power_MeV_mm = material_density * (electronic_stopping_MeV_um + nuclear_stopping_MeV_um)/10

        self.ionization_file = ionization_file
        self.max_ionization_energy_MeV = np.inf #highest energy with a known ionization fraction
        if type(ionization_file) != type(None):
            ion_Es, ion_frac = load_ionization_fractions(ionization_file, use_smoothed_ionization)
            self.max_ionization_energy_MeV = ion_Es[-1]
            #interpolate to get ionization fraction ateach stopping power energy
            self.ionization_fractions = np.interp(self.energy_MeV, ion_Es, ion_frac)
        else:
            self.ionization_fractions = np.ones(len(self.energy_MeV))
        
    def get_stopping_distance(self, E_MeV):
        '''
        returns stopping distance in mm
        '''
        return np.interp(E_MeV, self.energy_MeV, self.stopping_distance_mm)
    
    def get_energy_w_stopping_distance(self, distance_mm):
        return np.interp(distance_mm, self.stopping_distance_mm, self.energy_MeV)
    
    def get_energy_as_ionization(self, energies):
        '''
        Returns the part of each energy (MeV) deposited as ionization. Raises a ValueError for negative
        energies, or energies above the range of the ionization file. Energies between 0 and the lowest
        energy in the file are allowed, since every stopping particle passes through them.
        '''
        energies = np.asarray(energies)
        #tolerance is for rounding in the energy -> range -> energy conversion
        out_of_range = (energies < 0) | (energies > self.max_ionization_energy_MeV*(1 + 1e-9))
        if np.any(out_of_range):
            bad = energies[out_of_range]
            raise ValueError('%d energies (%g to %g MeV) are outside the 0 to %g MeV range of ionization file %s'
                             %(len(bad), np.min(bad), np.max(bad), self.max_ionization_energy_MeV, self.ionization_file))
        return np.interp(energies, self.energy_MeV, self.ionization_fractions)*energies
    
    def get_stopping_power(self, E_MeV):
        '''
        Returns stopping power in MeV/mm
        '''
        return np.interp(E_MeV, self.energy_MeV, self.stopping_power_MeV_mm)

    def get_stopping_power_after_distances(self, E0_MeV, distances_mm):
        '''
        Gets stopping power assuming particle starts at distance = 0. Will be 0 for distance
        less than 0 or once particle stops.
        distances_mm: array of distances at which to get stopping power
        '''
        distance_remaining = self.get_stopping_distance(E0_MeV) - distances_mm
        E_now = self.get_energy_w_stopping_distance(distance_remaining)
        to_return = self.get_stopping_power(E_now)
        to_return[distances_mm < 0] = 0
        #handle case where distance remaining is negative
        to_return[distance_remaining < 0] = 0
        return to_return

