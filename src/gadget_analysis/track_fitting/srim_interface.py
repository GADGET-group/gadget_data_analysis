import numpy as np
import os

class SRIM_Table:
    def __init__(self, data_path:str, material_density:float, ionization_file=None):
        '''
        data_path: path to SRIM file
        material_density: Density of material in mg/cm^3
        ionization file: Optional csv file with ion_energy in keV, fraction_energy_as_ionization. 
                         Ionization fraction is assumed to be 1 if not provided
        '''
        if not os.path.isabs(data_path):
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            candidate_path = os.path.join(repo_root, data_path)
            if os.path.exists(candidate_path):
                data_path = candidate_path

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

        if type(ionization_file) != type(None):
            #load data and sort by ascending energy
            ionization_data = np.loadtxt(ionization_file, skiprows=1, delimiter=',')
            ion_Es = ionization_data[:,0]/1000
            ion_frac = ionization_data[:,1]
            sort_i = np.argsort(ion_Es)
            ion_Es, ion_frac = ion_Es[sort_i], ion_frac[sort_i]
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

