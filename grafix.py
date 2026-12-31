################################################################
# Import modules
################################################################

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, BoundaryNorm
from math import *
import os
import re
import glob
from PIL import Image
import linear_stability as mother


################################################################
# Define ImagePlotter class
################################################################

class ImagePlotter:

    def __init__(self, setup, z, base_solution):

        self.setup = setup
        self.z = z
        self.base_solution = base_solution

    def plot_spectrum(self, eigenvalues):

        plt.figure(figsize=(8, 6))
        real_parts = np.real(eigenvalues)
        imag_parts = np.imag(eigenvalues)

        unstable = real_parts > 0
        stable = ~unstable

        plt.scatter(real_parts[stable], imag_parts[stable], color="blue", alpha=0.6, label="Stable")
        plt.scatter(real_parts[unstable], imag_parts[unstable], color="red", alpha=0.8, s=40, label="Unstable")

        plt.axvline(x=0, color="black", linestyle="--", linewidth=1)
        plt.xlabel("Growth Rate (Re(sigma))", fontsize=12)
        plt.ylabel("Oscillation Frequency (Im(sigma))", fontsize=12)
        plt.title("Linear Stability Eigenvalue Spectrum", fontsize=14)
        plt.grid(True, linestyle=":", alpha=0.7)
        plt.legend(loc="lower left")
        plt.tight_layout()

    def plot_top_eigenmodes(self, eigenvectors, eigenvalues, top_k=5):

        (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
        n_pts = self.setup['N'] + 1
        sorted_idx = np.argsort(np.real(eigenvalues))[::-1]

        for i in range(min(top_k, len(sorted_idx))):
            idx = sorted_idx[i]
            val = eigenvalues[idx]

            uz_profile = np.real(eigenvectors[n_pts : 2 * n_pts, idx])
            T_profile = np.real(eigenvectors[3 * n_pts : 4 * n_pts, idx])

            if np.max(np.abs(uz_profile)) > 0:
                uz_profile /= np.max(np.abs(uz_profile))
            if np.max(np.abs(T_profile)) > 0:
                T_profile /= np.max(np.abs(T_profile))

            label_str = f"Mode {i+1} ($\sigma$={val.real:.2f})"
            ax1.plot(uz_profile, self.z, linewidth=2, label=label_str)
            ax2.plot(T_profile, self.z, linewidth=2, label=label_str)

        ax1.axvline(x=0, color="black", linestyle="--", linewidth=0.8)
        ax1.set_ylabel("Vertical Coordinate ($z$)", fontsize=12)
        ax1.set_xlabel("Normalized Vertical Velocity ($u_z$)", fontsize=12)
        ax1.set_title("Vertical Velocity Eigenmodes", fontsize=13)
        ax1.grid(True, linestyle=":", alpha=0.7)

        ax2.axvline(x=0, color="black", linestyle="--", linewidth=0.8)
        ax2.set_xlabel("Normalized Temperature Perturbation ($T$)", fontsize=12)
        ax2.set_title("Temperature Eigenmodes", fontsize=13)
        ax2.grid(True, linestyle=":", alpha=0.7)
        ax2.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()

    def plot_analytical_temperature_profile(self, save=False):

        plt.figure(figsize=(9, 6))
        times = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        original_t = self.setup['t']

        for i, ti in enumerate(times):
            self.setup['t'] = ti
            Tb = self.base_solution.analytic_model_temp_profile(self.z)
            plt.plot(self.z, Tb, linewidth=1.5, label=f"t = {ti} s")

            if i == 0:
                self.setup['t'] = original_t
                T_main = self.base_solution.analytic_model_temp_profile(self.z)
                plt.plot(
                    self.z, T_main,
                    linewidth=2.5,
                    color='black',
                    label=f"This stability analysis: t = {original_t} s"
                )
                plt.scatter(
                    self.z, T_main,
                    color='black',
                    s=18,
                    zorder=5,
                    label=f"Grid points (N = {self.setup['N'] + 1})"
                )

        self.setup['t'] = original_t

        plt.xlabel("Vertical coordinate $z$ [m]", fontsize=12)
        plt.ylabel("$T(z,t)$ [K]", fontsize=12)
        plt.title("Harmonic Solution and Computational Grid", fontsize=14)
        plt.xlim(0, 0.05)
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        if save:
            save_path = (
                f"results2/p0_{self.setup['p0']}_TT_{self.setup['T_T']}"
                f"_TB_{self.setup['T_B']}_f_{self.setup['f']}/profile_t{self.setup['t']}.png"
            )
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close()

################################################################
# Define ResultPlotter class
################################################################

class ResultPlotter:

    def __init__(self, p0, TT, TB, f, t):

        data = pd.read_csv(f'results2/p0_{p0}_TT_{TT}_TB_{TB}_f_{f}/stability_t{t}.csv')
        output_path = f'results2/p0_{p0}_TT_{TT}_TB_{TB}_f_{f}/images/stability_t{t}.png'

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        grid = data.pivot_table(
            index='A_T [mK]',
            columns='kx',
            values='stability',
            aggfunc='mean'
        )

        plt.figure(figsize=(8, 6))

        cmap = ListedColormap(['blue', 'red'])
        norm = BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)

        plt.pcolormesh(
            grid.columns,
            grid.index,
            grid.values,
            cmap=cmap,
            norm=norm,
            shading='nearest'
        )

        cbar = plt.colorbar(ticks=[0, 1])
        cbar.ax.set_yticklabels(['Stable', 'Unstable'])
        cbar.set_label('Stability')

        plt.xlabel(r'$k_x$')
        plt.ylabel(r'$A_T$ [K]')
        plt.xlim(-1,1001)
        plt.ylim(-0.001,1.001)

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.show()
        plt.close()


################################################################
# Define AnimationPlotter class
################################################################

class AnimationPlotter:

    def __init__(self, setup, A_T=0.05):
        self.p0 = setup['p0']
        self.TT = setup['T_T']
        self.TB = setup['T_B']
        self.f = setup['f']
        self.A_T = float(np.max(setup['A_T'])) if A_T is None else float(A_T)
        self.data_dir = f'results2/p0_{self.p0}_TT_{self.TT}_TB_{self.TB}_f_{self.f}/images'

        # LinearStability expects a scalar A_T to compute fluid properties & 'mu'
        single_setup = setup.copy()
        single_setup['A_T'] = self.A_T

        ls = mother.LinearStability(single_setup)
        self.setup = ls.setup
        self.z = ls.z
        self.base_solution = ls.base_solution

    def _find_stability_images(self):
        pattern = os.path.join(self.data_dir, 'stability_t*.png')
        files = glob.glob(pattern)

        timed_files = []
        for path in files:
            match = re.search(r'stability_t([0-9.]+)\.png$', os.path.basename(path))
            if match:
                t_str = match.group(1)
                timed_files.append((float(t_str), t_str, path))

        return sorted(timed_files, key=lambda x: x[0])

    def _precompute_profiles(self, timed_files):
        """Compute analytical T(z, t) for every frame so y-limits stay fixed."""
        profiles = {
            t_val: self.base_solution.analytic_model_temp_profile(self.z, t=t_val)
            for t_val, _, _ in timed_files
        }
        T_min = min(np.min(p) for p in profiles.values())
        T_max = max(np.max(p) for p in profiles.values())
        T_pad = 0.05 * (T_max - T_min) if T_max > T_min else 0.1
        return profiles, (T_min - T_pad, T_max + T_pad)

    def _make_sine_frame(self, t_val, t_min, t_max, temp_path):
        t_curve = np.linspace(t_min, t_max, 500)
        y_curve = self.A_T * np.cos(2 * np.pi * self.f * t_curve)
        y_curr = self.A_T * np.cos(2 * np.pi * self.f * t_val)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.plot(t_curve, y_curve, color='black', linewidth=2)
        ax.scatter([t_val], [y_curr], color='limegreen', s=120, zorder=5, edgecolor='black')

        ax.set_xlabel('Time $t$ [s]')
        ax.set_ylabel('$A_T \\cos(2\\pi f t)$')
        ax.set_title(f'Top plate modulation (t = {t_val:g} s)')
        ax.set_xlim(t_min, t_max)
        ax.set_ylim(-1.15 * self.A_T, 1.15 * self.A_T)
        ax.grid(True, linestyle=':', alpha=0.7)

        plt.tight_layout()
        plt.savefig(temp_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)

    def _make_profile_frame(self, t_val, profiles, ylim, temp_path):
        fig, ax = plt.subplots(figsize=(6, 6))

        # Faint background curves for all timestamps
        for Tb in profiles.values():
            ax.plot(self.z, Tb, color='gray', alpha=0.25, linewidth=1.0)

        # Highlighted curve for current timestamp
        T_curr = profiles[t_val]
        ax.plot(self.z, T_curr, color='black', linewidth=2.5, label=f't = {t_val:g} s')
        ax.scatter(
            self.z, T_curr, color='black', s=15, zorder=5,
            label=f"Grid points (N = {self.setup['N'] + 1})"
        )

        ax.set_xlabel('Vertical coordinate $z$ [m]')
        ax.set_ylabel('$T(z,t)$ [K]')
        ax.set_title(f'Analytical Profile (t = {t_val:g} s)')
        ax.set_xlim(0, 0.05)
        ax.set_ylim(ylim)
        ax.grid(True, linestyle=':', alpha=0.7)
        ax.legend(loc='upper right')

        plt.tight_layout()
        plt.savefig(temp_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)

    @staticmethod
    def _combine_side_by_side(*image_paths):
        """Open any number of PNGs, match their heights, and stitch horizontally."""
        imgs = [Image.open(p).convert('RGBA') for p in image_paths]
        target_height = imgs[0].height

        resized = []
        for img in imgs:
            if img.height != target_height:
                new_width = int(img.width * (target_height / img.height))
                img = img.resize((new_width, target_height), Image.Resampling.LANCZOS)
            resized.append(img)

        total_width = sum(img.width for img in resized)
        combined = Image.new('RGB', (total_width, target_height), color=(255, 255, 255))

        x_offset = 0
        for img in resized:
            combined.paste(img, (x_offset, 0), mask=img)
            x_offset += img.width

        return combined

    def create_animation(self, duration_ms=800):
        output_name=f'stability_animation_AT{self.A_T}.gif'
        timed_files = self._find_stability_images()
        if not timed_files:
            raise FileNotFoundError(f"No stability_t*.png files found in {self.data_dir}")

        t_min = min(t for t, _, _ in timed_files)
        t_max = max(t for t, _, _ in timed_files)
        if t_max == t_min:
            t_max = t_min + 1.0 / self.f

        profiles, ylim = self._precompute_profiles(timed_files)

        frames = []
        temp_sine_path = os.path.join(self.data_dir, '_tmp_sine.png')
        temp_profile_path = os.path.join(self.data_dir, '_tmp_profile.png')

        for t_val, t_str, stab_path in timed_files:
            self._make_sine_frame(t_val, t_min, t_max, temp_sine_path)
            self._make_profile_frame(t_val, profiles, ylim, temp_profile_path)
            frames.append(
                self._combine_side_by_side(stab_path, temp_sine_path, temp_profile_path)
            )

        for tmp in (temp_sine_path, temp_profile_path):
            if os.path.exists(tmp):
                os.remove(tmp)

        output_path = os.path.join(self.data_dir, output_name)
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0
        )
        print(f"Saved animation with {len(frames)} frames to: {output_path}")
        return output_path
        

        

