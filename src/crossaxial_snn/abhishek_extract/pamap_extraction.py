"""
PAMAP Dataset Extraction Module

This module handles the extraction and preprocessing of PAMAP2 dataset.
"""
import os
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import logging
from crossaxial_snn.abhishek_extract.signal_processing_utils import (
    butter_bandpass,
    butter_lowpass,
)
from scipy.constants import g

logger = logging.getLogger(__name__)

class PAMAPExtractor:
    """Extracts and preprocesses PAMAP2 dataset"""
    
    def __init__(self, data_path: str, window_seconds: float = 10.0, 
                 window_stride_seconds: float = 5.0, sampling_rate: int = 100, filter_low: float = 0.5, 
                 filter_high: float = 12.0, filter_order: int = 6, reload=False,
                 intermidiate_save_path: Optional[str] = None, remove_frequencies=None):
        """
                Initializes the data extraction class for the PAMAP2 dataset.
                Args:
                    data_path (str): Path to the dataset directory or file.
                    sequence_length (int, optional): Length of each data sequence/window. Defaults to 100.
                    window_stride_seconds (float, optional): Stride (step) size for moving the window. Defaults to 5.0.
                    sampling_rate (int, optional): Sampling rate of the data in Hz. Defaults to 100.
                    filter_low (float, optional): Low cutoff frequency for the bandpass filter in Hz. Defaults to 0.5.
                    filter_high (float, optional): High cutoff frequency for the bandpass filter in Hz. Defaults to 12.0.
                    filter_order (int, optional): Order of the bandpass filter. Defaults to 4.
                Attributes:
                    data_path (str): Path to the dataset.
                    sequence_length (int): Length of each data sequence.
                    window_stride_seconds (float): Stride (step) size for moving the window.
                    sampling_rate (int): Data sampling rate.
                    low (float): Low cutoff frequency for filtering.
                    high (float): High cutoff frequency for filtering.
                    order (int): Filter order.
                    activity_map (dict): Mapping of activity IDs to activity names for PAMAP2.
                """
        
        self.data_path = data_path
        self.window_seconds = window_seconds
        self.window_stride_seconds = window_stride_seconds
        self.sampling_rate = sampling_rate
        self.low = filter_low
        self.high = filter_high
        self.order = filter_order
        self.reload = reload
        self.intermidiate_save_path = intermidiate_save_path

        # PAMAP2 activity mapping
        self.activity_map = {
            0: 'other',
            1: 'lying',
            2: 'sitting',
            3: 'standing',
            4: 'walking',
            5: 'running',
            6: 'cycling',
            7: 'Nordic walking',
            9: 'watching TV',
            10: 'computer work',
            11: 'car driving',
            12: 'ascending stairs',
            13: 'descending stairs',
            16: 'vacuum cleaning',
            17: 'ironing',
            18: 'folding laundry',
            19: 'house cleaning',
            20: 'playing soccer',
            24: 'rope jumping'
        }

        self.activity_keep = [1,2,3,4,12,13,16,17]
        
    def extract_data(self) -> Dict[str, np.ndarray]:
        """
        Extract and preprocess PAMAP2 dataset
        
        Returns:
            Dict containing extracted sensor data and labels
        """
        logger.info("Starting PAMAP2 data extraction...")
        
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"PAMAP2 data path {self.data_path} not found.")
        
        # Load PAMAP2 data
        return self._load_data()
        
    def _load_data(self) -> Dict[str, np.ndarray]:

        if self.intermidiate_save_path is not None and not self.reload:
            # Check if preprocessed data exists
            data_file = os.path.join(self.intermidiate_save_path, f"pamap_w{self.window_seconds}_s{self.window_stride_seconds}_f{self.low}{self.high}{self.order}.npz")
            if os.path.exists(data_file):
                logger.info(f"Loading preprocessed PAMAP2 data from {data_file}")
                loaded = np.load(data_file, allow_pickle=True)

                # Validate shapes
                sensor_data = loaded['sensor_data']
                labels = loaded['labels']
                subject_id = loaded['subject_id']
                
                assert len(sensor_data) == len(labels) == len(subject_id), "Inconsistent data lengths"
                logger.info(f"Loaded {len(sensor_data)} windows with shape {sensor_data.shape}")
                
                return {
                    'sensor_data': sensor_data,
                    'labels': labels,
                    'subject_id': subject_id
                }

        """Load real PAMAP2 data from files"""
        all_windows = []
        all_labels = []
        all_subject_id = []
        
        # PAMAP2 files are typically named subject101.dat, subject102.dat, etc.
        dat_files = sorted(f for f in os.listdir(self.data_path) if f.endswith(".dat"))
        for filename in dat_files:
            subject_id = int(filename.replace("subject", "").replace(".dat", ""))
            filepath = os.path.join(self.data_path, filename)
            logger.info("Processing %s…", filename)
            print(f"  extract {filename}…", flush=True)
            data, labels = self._process_pamap_file(filepath)

            windows, labels = self._extract_suitable_windows(data, labels)
            # Convert labels into their text form
            labels = [self.activity_map[label] for label in labels]

            all_windows.extend(windows)
            all_labels.extend(labels)
            all_subject_id.extend([subject_id] * len(labels))
            print(f"    -> {len(windows)} windows", flush=True)


        if not all_windows:
            raise FileNotFoundError("No valid PAMAP2 data files found")
        
        all_windows = np.array(all_windows)
        all_labels = np.array(all_labels)
        all_subject_id = np.array(all_subject_id)

        #Print class distributions
        unique, counts = np.unique(all_labels, return_counts=True)
        class_distribution = dict(zip(unique, counts))
        logger.info(f"PAMAP2 Class Distribution: {class_distribution}")
        
        if self.intermidiate_save_path is not None:
            os.makedirs(self.intermidiate_save_path, exist_ok=True)
            data_file = os.path.join(self.intermidiate_save_path, f"pamap_w{self.window_seconds}_s{self.window_stride_seconds}_f{self.low}{self.high}{self.order}.npz")
            logger.info(f"Saving preprocessed PAMAP2 data to {data_file}")
            np.savez_compressed(data_file, sensor_data=all_windows, labels=all_labels, subject_id=all_subject_id)

        return {
            'sensor_data': all_windows,
            'labels': all_labels,
            'subject_id': all_subject_id
        }
    
    def _process_pamap_file(self, filepath: str) -> Tuple[np.ndarray, np.ndarray]:
        """Process a single PAMAP2 data file.

        Same policy as Abhishek's original (cols 0,1,4,5,6 → dropna → /g).
        Uses NumPy load instead of pandas read_csv for Protocol .dat speed.
        """
        # timestamp, label, hand acc16 xyz (m/s^2); drop any-NaN rows
        raw = np.loadtxt(filepath)
        cols = raw[:, [0, 1, 4, 5, 6]].astype(np.float64)
        cols = cols[~np.isnan(cols).any(axis=1)]
        acceleration_data = (cols[:, 2:5] / g).astype(np.float32)
        labels = cols[:, 1].astype(int)
        return acceleration_data, labels
    
    def _extract_suitable_windows(self, signal: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extracts overlapping windows from the input signal and corresponding labels.

        Parameters:
            signal (np.ndarray): Input signal array of shape (T, 3), where T is the number of time steps.
            labels (np.ndarray): Label array of shape (T, 1), corresponding to each time step in the signal.

        Returns:
            Tuple[np.ndarray, np.ndarray]: 
                - windows: Array of shape (num_windows, sequence_length, 3) containing the extracted signal windows.
                - window_labels: Array of shape (num_windows, 1) containing the corresponding label windows.

        Notes:
            - The window size is determined by self.sequence_length.
            - The overlap between consecutive windows is determined by self.overlap (a float between 0 and 1).
            - Windows are extracted with the specified overlap, and only complete windows are included.
        """

        

        bandpass_signal = butter_bandpass(signal, self.low, self.high, self.sampling_rate, self.order)
        lowpass_signal = butter_lowpass(signal, self.low, self.sampling_rate, self.order)
        unfiltered_signal = signal

        # Get rid of edges as they get corrupted due to filtering
        # Adaptive trimming: scale with window size but cap between 0.5s and 2.0s
        edge_seconds = min(2.0, max(0.5, self.window_seconds * 0.5))
        edge = int(self.sampling_rate * edge_seconds)
        lowpass_signal = lowpass_signal[edge:-edge]
        bandpass_signal = bandpass_signal[edge:-edge]
        unfiltered_signal = unfiltered_signal[edge:-edge]
        labels = labels[edge:-edge]

        assert len(bandpass_signal) == len(labels), "Filtered signal and labels length mismatch after edge trimming"
        assert len(lowpass_signal) == len(labels), "Lowpass signal and labels length mismatch after edge trimming"
        assert len(unfiltered_signal) == len(labels), "Unfiltered signal and labels length mismatch after edge trimming"

        # Extract windows
        indices = self._get_window_indices(bandpass_signal.shape[0], self.window_seconds, 
                                           self.window_stride_seconds, self.sampling_rate)
        windows_bandpass = np.array([bandpass_signal[start:end] for start, end in indices])
        windows_lowpass = np.array([lowpass_signal[start:end] for start, end in indices])
        windows_unfiltered = np.array([unfiltered_signal[start:end] for start, end in indices])
        window_labels = np.array([labels[start:end] for start, end in indices])
        

        # Keep windows that have a single desired activity with >70% presence
        valid_windows = []
        valid_window_labels = []
        for i, wl in enumerate(window_labels):
            counts = np.bincount(wl)
            total = len(wl)
            keep = False
            dominant_activity = None
            
            # # Check if any desired activity has >90% presence
            # for act in self.activity_keep:
            #     if act < len(counts) and counts[act] / total > 0.9:
            #         keep = True
            #         dominant_activity = act
            #         break  # Found a dominant desired activity

            if counts[0] / total < 0.5:
                # Get a majority vote 
                dominant_activity = self._majority_vote(wl)
                if dominant_activity in self.activity_keep:
                    keep = True
                    
            if keep:
                valid_windows.append((windows_bandpass[i], windows_lowpass[i], windows_unfiltered[i]))
                # Use the dominant activity as the label (guaranteed to be from activity_keep)
                valid_window_labels.append(dominant_activity)

        valid_windows = np.array(valid_windows)
        valid_window_labels = np.array(valid_window_labels)
        return valid_windows, valid_window_labels

    def _majority_vote(self, row):
        vals, counts = np.unique(row, return_counts=True)
        return vals[np.argmax(counts)].astype(int)

    def _get_window_indices(self, num_samples_in_signal: int, window_size: float, window_stride: float, sampling_rate: int) -> List[Tuple[int, int]]:
        """
        Generate start and end indices for windowed segments using a sliding window approach.
        Args:
            num_samples_in_signal (int): Total number of samples in the input signal.
            window_size (float): Size of each window in seconds.
            window_stride (float): Stride (step_size) of moving the window in seconds.
            sampling_rate (int): Sampling rate of the signal in Hz.
        Returns:
            List[Tuple[int, int]]: A list of tuples, each containing the start and end indices of a window segment.
        """
        
        window_len = int(window_size * sampling_rate)
        stride = int(window_stride * sampling_rate)
        
        # Calculate number of windows that fit
        num_windows = (num_samples_in_signal - window_len) // stride + 1
        
        # Vectorized generation of start indices
        starts = np.arange(num_windows) * stride
        ends = starts + window_len
        
        # Safety check: filter out any windows that exceed signal length
        valid_mask = ends <= num_samples_in_signal
        starts = starts[valid_mask]
        ends = ends[valid_mask]
        
        return [(int(s), int(e)) for s, e in zip(starts, ends)]



