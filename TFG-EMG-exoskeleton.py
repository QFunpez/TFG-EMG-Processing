# Import necessary libraries
import pyemgpipeline as pep
import pandas as pd
import numpy as np
import os
from matplotlib.figure import SubplotParams
from scipy.signal import filtfilt
from scipy.interpolate import interp1d
from scipy.signal import find_peaks

devices = {"Armeo":"armeo", "Power":"power"}
velocities = ["42","60","78"]
muscles    = ["biceps","triceps"]

# Butterworth filter configuration
butter_b = [0.5139044, 0.0000000, -2.0556177, 0.0000000, 3.0834266, 0.0000000, -2.0556177, 0.0000000, 0.5139044]
butter_a = [1.0000000, -0.6755365, -2.4805579, 1.1749712, 2.6492236, -0.7716328, -1.3369744, 0.1783695, 0.2641028]

# General dictionary to store all DataFrames organized by type and patient
patient_data = {
    "armeo_mvc_flex":  {},
    "armeo_mvc_ext":   {},
    "armeo_bpm42":     {},
    "armeo_bpm60":     {},
    "armeo_bpm78":     {},
    "power_mvc_flex":  {},
    "power_mvc_ext":   {},
    "power_bpm42":     {},
    "power_bpm60":     {},
    "power_bpm78":     {}
}

# List of types tests performed
exercise_type = ["mvc flex","mvc ext","42s","60s","78s"]


# Function to filter a signal using a Butterworth filter
def filter_signal(signal, b, a):
    return filtfilt(b, a, signal) 

# Function to compute the RMS of a signal
def compute_rms(signal, fz, window_size_s = 0.025, overlap_s = 0.0125):
    """
    Compute RMS envelope with a sliding window approach.

    Parameters:
    - signal (array): EMG signal to be processed.
    - fs (int): Sampling frequency in Hz.
    - window_size_s (float): Window size in seconds (default: 0.025 s).
    - overlap_s (float): Overlap size in seconds (default: 0.0125 s).

    Returns:
    - rms_values (array): RMS envelope of the signal.
    """
    window_size = int(window_size_s * fz)
    step_size = int(overlap_s * fz)
    rms_values = np.zeros(len(signal))
            
    # Compute RMS values in a sliding window
    rms_values = []
    rms_time = []

    for i in range(0, len(signal) - window_size, step_size):
        window = signal[i:i + window_size]
        rms_values.append(np.sqrt(np.mean(window ** 2)))
        rms_time.append(i + window_size // 2)  # Center RMS in the window

    # Convert to NumPy arrays
    rms_values = np.array(rms_values)
    rms_time = np.array(rms_time)

    # Ensure RMS output has the same length as the original signal
    full_time = np.arange(len(signal))  # Original time indices
    interp_func = interp1d(rms_time, rms_values, kind='linear', fill_value='extrapolate')
    interpolated_rms = interp_func(full_time)

    return interpolated_rms
    
# Function to load and process mDurance data
def process_mdurance(file_path, fs):
    df = pd.read_csv(file_path, delimiter=';')
    df['time'] = np.arange(len(df))/fs
    df.columns = ['window_angles', 'angles_biceps_triceps', 'signal_biceps', 'signal_triceps', 'time']
    muscles = ['biceps', 'triceps']
    scientific_name = {'biceps':  'biceps brachii', 'triceps': 'triceps longus'}

    for m in muscles:
        signal_columns   = f'signal_{m}' 
        filtered_columns  = f'filtered_signal_{m}'
        df[signal_columns] = df[signal_columns] * 1e-6
        df[filtered_columns] = filter_signal(df[signal_columns], butter_b, butter_a)
    
    for m in muscles:
        filtered_columns = f'filtered_signal_{m}'
        signal_array = df[filtered_columns].to_numpy()
        trial_name = f"mDurance Test {scientific_name[m]}" 
        channel_names = [scientific_name[m]]
        emg_plot_params = pep.plots.EMGPlotParams(n_rows=1, fig_kwargs={'figsize': (12, 8), 'dpi': 80, 'subplotpars': SubplotParams(wspace=0, hspace=0.6)}, line2d_kwargs={'color': 'blue'})
        emg = pep.wrappers.EMGMeasurement(data=signal_array, hz=fs, trial_name=trial_name, channel_names=channel_names, emg_plot_params=emg_plot_params)
        emg.apply_dc_offset_remover()
        df[f'no_offset_{m}'] = emg.data
        emg.apply_full_wave_rectifier()
        df[f'envelope_{m}'] = emg.data
        emg.apply_linear_envelope()   
        df[f'linear_envelope_{m}'] = emg.data
        df[f'rms_envelope_{m}'] = compute_rms(df[f'envelope_{m}'].to_numpy(), fs)
    return df


# Function to load patient data
def load_data():
    print("Loading and processing data...")
    
    fs_mdurance = 1024

    base_path = os.path.join(os.getcwd(), 'Data')

    if os.path.exists(base_path):
        patients = [folder for folder in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, folder))]
        for patient in patients:
            patient_path = os.path.join(base_path, patient)
            try:
                with os.scandir(patient_path) as entries:
                    for entry in entries:
                        if entry.is_file():
                            file_path = entry.path
                            file_name = entry.name
                            
                            try:   
                                
                                if file_name.endswith('armeo_mvc_flex.csv'):
                                    df = process_mdurance(file_path, fs_mdurance)
                                    patient_data["armeo_mvc_flex"][patient] = df
                                    print(f"Data for {patient} (armeo_mvc_flex) loaded from {file_name}")

                                elif file_name.endswith('armeo_mvc_ext.csv'):
                                    df = process_mdurance(file_path, fs_mdurance)
                                    patient_data["armeo_mvc_ext"][patient] = df
                                    print(f"Data for {patient} (armeo_mvc_ext) loaded from {file_name}")

                                elif file_name.endswith('armeo_bpm42.csv'):
                                    df = process_mdurance(file_path, fs_mdurance)
                                    patient_data["armeo_bpm42"][patient] = df
                                    print(f"Data for {patient} (armeo_bpm42) loaded from {file_name}")

                                elif file_name.endswith('armeo_bpm60.csv'):
                                    df = process_mdurance(file_path, fs_mdurance)
                                    patient_data["armeo_bpm60"][patient] = df
                                    print(f"Data for {patient} (armeo_bpm60) loaded from {file_name}")

                                elif file_name.endswith('armeo_bpm78.csv'):
                                    df = process_mdurance(file_path, fs_mdurance)
                                    patient_data["armeo_bpm78"][patient] = df
                                    print(f"Data for {patient} (armeo_bpm78) loaded from {file_name}")

                                elif file_name.endswith('power_mvc_flex.csv'):
                                    df = process_mdurance(file_path, fs_mdurance)
                                    patient_data["power_mvc_flex"][patient] = df
                                    print(f"Data for {patient} (power_mvc_flex) loaded from {file_name}")

                                elif file_name.endswith('power_mvc_ext.csv'):
                                    df = process_mdurance(file_path, fs_mdurance)
                                    patient_data["power_mvc_ext"][patient] = df
                                    print(f"Data for {patient} (power_mvc_ext) loaded from {file_name}")

                                elif file_name.endswith('power_bpm42.csv'):
                                    df = process_mdurance(file_path, fs_mdurance)
                                    patient_data["power_bpm42"][patient] = df
                                    print(f"Data for {patient} (power_bpm42) loaded from {file_name}")

                                elif file_name.endswith('power_bpm60.csv'):
                                    df = process_mdurance(file_path, fs_mdurance)
                                    patient_data["power_bpm60"][patient] = df
                                    print(f"Data for {patient} (power_bpm60) loaded from {file_name}")

                                elif file_name.endswith('power_bpm78.csv'):
                                    df = process_mdurance(file_path, fs_mdurance)
                                    patient_data["power_bpm78"][patient] = df
                                    print(f"Data for {patient} (power_bpm78) loaded from {file_name}")


                            except Exception as e:
                                print(f"Error processing file {file_name} for {patient}: {e}")
            except Exception as e:
                print(f"Error processing folder for {patient}: {e}")
    else:
        print("Data folder not found.")
    return True


#Function to normalize data of the tests with bpm, using the peak of MVC from RMS and converts it to %MVC.
def normalize_data(patient):
    if patient == 'all':
        patients = list_patients()
    else:
        patients = [patient]

    muscles = ['biceps', 'triceps']
    types_to_norm = [
        "armeo_bpm42","armeo_bpm60","armeo_bpm78",
        "power_bpm42","power_bpm60","power_bpm78"
    ]

    for p in patients:
        mvc_peak = {'armeo': {}, 'power': {}}
        for device in ['armeo','power']:
            for m in muscles:
                vals = []
                for k in [f"{device}_mvc_flex", f"{device}_mvc_ext"]:
                    if p in patient_data[k]:
                        vals.append(patient_data[k][p][f"rms_envelope_{m}"].max())
                mvc_peak[device][m] = max(vals) if vals else 0.0

        for data_type in types_to_norm:
            if p not in patient_data[data_type]:
                continue
            df = patient_data[data_type][p].copy()
            device = 'armeo' if data_type.startswith('armeo_') else 'power'
            for m in muscles:
                col = f"rms_envelope_{m}"
                x = df[col]
                mn = x.min()
                pk = mvc_peak[device][m]
                if pk <= mn:
                    raise ValueError(f"invalid MVC peak ({pk}) for {device} {m}")
                df[col] = (x - mn) / (pk - mn)

            patient_data[data_type][p] = df

    return True


# Function to normalize a signal
def normalize_signal(signal):
    return (signal - signal.min()) / (signal.max() - signal.min())



# Function to list patients in the database
def list_patients():
    l1  = set(patient_data["armeo_mvc_flex"].keys())
    l2  = set(patient_data["armeo_mvc_ext"].keys())
    l3  = set(patient_data["armeo_bpm42"].keys())
    l4  = set(patient_data["armeo_bpm60"].keys())
    l5  = set(patient_data["armeo_bpm78"].keys())
    l6  = set(patient_data["power_mvc_flex"].keys())
    l7  = set(patient_data["power_mvc_ext"].keys())
    l8  = set(patient_data["power_bpm42"].keys())
    l9  = set(patient_data["power_bpm60"].keys())
    l10 = set(patient_data["power_bpm78"].keys())

    patients = sorted(list(set(l1) & set(l2) & set(l3) & set(l4) & set(l5) & set(l6) & set(l7) & set(l8) & set(l9) & set(l10)))
    
    return patients

# Function to display patients in the database
def show_patients():
    print("Patients in the database:")
    print(list_patients())
    
    return True

# Function to exit the program
def exit_program():
    print('Exiting the program...')
    return False


#Function to calculate statistics, it detects the peaks of the RMS for each patient and calculates their mean (%MVC), it then creates a table with mean +/- std between patients 
def calculate_statistics():
    devices    = {"Armeo": "armeo", "Power": "power"}
    velocities = ["42","60","78"]
    muscles    = ["biceps","triceps"]
    fs         = 1024  
    statistics = []

    for device, device_key in devices.items():
        for vel in velocities:
            key = f"{device_key}_bpm{vel}"
            if key not in patient_data or not patient_data[key]:
                continue
            min_dist = int(fs * (60.0/float(vel)) * 0.5)

            for m in muscles:
                patient_means = []
                pair_patient_mean = [] 
                for patient, df in patient_data[key].items():
                    rms = df[f"rms_envelope_{m}"].to_numpy()
                    rms_pct = rms * 100  
                    peaks_idx, _ = find_peaks(rms_pct, distance=min_dist)
                    if len(peaks_idx)==0:
                        continue
                    subj_val = rms_pct[peaks_idx].mean()   
                    patient_means.append(subj_val)            
                    pair_patient_mean.append((patient, subj_val)) 

                if not patient_means:
                    continue

                print(f"\n Means for test {device} , {m} , {vel} bpm")
                for pat, val in sorted(pair_patient_mean):
                    print(f" For {pat} = {val:.2f}")

                group_mean = np.mean(patient_means)
                group_std  = np.std(patient_means, ddof=1) 

                statistics.append({
                    "Device":   device,
                    "Muscle":   m,
                    "Velocity": vel,
                    "Mean(%MVC)":  group_mean,
                    "Std":   group_std
                })

    df_sum = pd.DataFrame(statistics)

    table = df_sum.pivot_table(
        index=["Device","Muscle"],
        columns="Velocity",
        values=["Mean(%MVC)","Std"]
    )
    print("\n")
    print(table)
    print("\n")



#Function to creat a menu with the options of loading and filtering data, normalizing and calculating statistics
def menu():
    options = {
        1: load_data,
        2: show_patients,
        3: normalize_data,
        4: calculate_statistics,
        0: exit_program
    }

    while True:
        print("|----------------------------|")
        print("|            Menu:           |")
        print("|----------------------------|")
        print("| 1. Load data               |")
        print("| 2. Show patients           |")
        print("| 3. Normalize data          |")
        print("| 4. Calculate statistics    |")
        print("| 0. Exit                    |")
        print("|----------------------------|")

        try:
            choice = int(input("Enter an option: "))
            if choice in options:
                if choice == 0:
                    print("Exiting the program...")
                    break
                if choice == 3:
                    to_all = input("Apply to all patients? (yes/no): ").strip().lower()
                    if to_all in ("yes", "y"):
                        continue_execution = options[choice]("all")
                    else:
                        while True:
                            patient = input("Enter the patient's name: ")
                            if patient in list_patients():
                                break
                            else:
                                print(f"Error: The patient '{patient}' does not exist.")
                        continue_execution = options[choice](patient)
                else:
                    continue_execution = options[choice]()
                if continue_execution is False:
                    print("Returning to the main menu...")
                    continue
            else:
                print("Invalid option. Please choose a valid option.")
        except ValueError:
            print("Please enter an integer.")

    print("Program finished.")


# Main function
if __name__ == "__main__":
    menu()

