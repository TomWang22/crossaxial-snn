import numpy as np

from pathlib import Path

from crossaxial_snn import encode_window, events_to_occupancy_frames
from crossaxial_snn.viz_planes import build_three_plane_gif

path = "data/raw/mhealth/MHEALTHDATASET/mHealth_subject1.log"
data = np.loadtxt(path, usecols=(14, 15, 16, 23))
labels = data[:, 3].astype(int)
window_size = 500

for start in range(len(labels) - window_size + 1):
    stop = start + window_size
    label = labels[start]
    if label != 0 and np.all(labels[start:stop] == label):
        window = data[start:stop, :3]
        print("Начальный индекс:", start)
        print("Метка активности:", label)
        print("Размер окна:", window.shape)

        window_g = window / 9.80665
        events = encode_window(window_g)
        xy, yz, xz = events_to_occupancy_frames(events, t_len=len(window_g))

        output_dir = Path("outputs/mhealth/verification")
        output_dir.mkdir(parents=True, exist_ok=True)
        tensor_path = output_dir / "subject1_window.npz"
        gif_path = output_dir / "subject1_window.gif"

        np.savez_compressed(tensor_path, xy=xy, yz=yz, xz=xz)

        with np.load(tensor_path) as frames:
            build_three_plane_gif(
                frames["xy"], frames["yz"], frames["xz"], gif_path,
                mode="exact", playback_fps=25,
            )

        print("Размер кадров каждой проекции:", xy.shape)
        print("Тензоры:", tensor_path)
        print("GIF:", gif_path)
        break