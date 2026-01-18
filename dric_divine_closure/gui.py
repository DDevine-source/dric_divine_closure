# dric_divine_closure/gui.py

import os
import tkinter as tk
from tkinter import ttk, StringVar, DoubleVar, IntVar, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from PIL import Image

from dric_divine_closure.selectors import ClosureSelector

# ─── human‐readable method names ──────────────────────────────────────────────
METHOD_NAMES = {
    'method0': "Mean-FLAME (mean-only closure)",
    'method1': "MoM-FLAME (variance closure)",
    'method2': "SOM-FLAME (seed-optimizing MoM FLAME)",
    'method3': "Φ-FLAME (golden-ratio closure)",
}
LABEL_TO_KEY = {v: k for k, v in METHOD_NAMES.items()}


class ClosureGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("DRIC Closure Visualizer")
        self.geometry("1100x700")

        # μ, ν, λ variables
        self.mu_var        = DoubleVar(value=1.0)
        self.nu_var        = DoubleVar(value=0.1)
        self.lam_var       = DoubleVar(value=0.0)
        # # States & # Discrete
        self.nb_states_var = IntVar(value=60)
        self.nb_hybrid_var = IntVar(value=10)
        # override + criterion
        self.criterion_var = StringVar(value="auto")
        # which static map to show
        self.map_var       = StringVar(value="contour")

        self._build_controls()
        self._build_canvas()

    def _build_controls(self):
        frm = ttk.Frame(self)
        frm.pack(side=tk.TOP, fill=tk.X, padx=10, pady=8)

        # — μ slider + entry
        ttk.Label(frm, text="μ (birth rate):").grid(row=0, column=0, sticky=tk.W)
        ttk.Scale(frm, from_=0.1, to=100.0, variable=self.mu_var,
                  orient=tk.HORIZONTAL, length=200).grid(row=0, column=1, padx=5)
        ttk.Entry(frm, textvariable=self.mu_var, width=6).grid(row=0, column=2, sticky=tk.W)

        # — ν slider + entry
        ttk.Label(frm, text="ν (death rate):").grid(row=1, column=0, sticky=tk.W)
        ttk.Scale(frm, from_=0.01, to=100.0, variable=self.nu_var,
                  orient=tk.HORIZONTAL, length=200).grid(row=1, column=1, padx=5)
        ttk.Entry(frm, textvariable=self.nu_var, width=6).grid(row=1, column=2, sticky=tk.W)

        # — λ slider + entry
        ttk.Label(frm, text="λ (coupling):").grid(row=2, column=0, sticky=tk.W)
        ttk.Scale(frm, from_=0.0, to=0.1, variable=self.lam_var,
                  orient=tk.HORIZONTAL, length=200).grid(row=2, column=1, padx=5)
        ttk.Entry(frm, textvariable=self.lam_var, width=6).grid(row=2, column=2, sticky=tk.W)

        # — Override combobox
        ttk.Label(frm, text="Override method:")\
            .grid(row=0, column=3, sticky=tk.W, padx=(20,2))
        labels = ["Auto"] + list(METHOD_NAMES.values())
        self.override_combo = ttk.Combobox(
            frm, values=labels, state="readonly", width=27
        )
        self.override_combo.grid(row=0, column=4, sticky=tk.W)
        self.override_combo.set("Auto")

        # — # States
        ttk.Label(frm, text="# States:")\
            .grid(row=0, column=5, sticky=tk.W, padx=(20,2))
        ttk.Entry(frm, textvariable=self.nb_states_var, width=5)\
            .grid(row=0, column=6, sticky=tk.W)

        # — Run button
        ttk.Button(frm, text="Run & Plot", command=self._on_run)\
            .grid(row=0, column=7, padx=10)

        # — Pick‐by‐criterion
        ttk.Label(frm, text="Pick by criterion:")\
            .grid(row=1, column=3, sticky=tk.W, padx=(20,2))
        ttk.OptionMenu(
            frm, self.criterion_var, "auto",
            "auto", "best_front", "best_front_nozero",
            "best_tail", "best_total"
        ).grid(row=1, column=4, sticky=tk.W)

        # — # Discrete
        ttk.Label(frm, text="# Discrete:")\
            .grid(row=1, column=5, sticky=tk.W, padx=(20,2))
        ttk.Entry(frm, textvariable=self.nb_hybrid_var, width=5)\
            .grid(row=1, column=6, sticky=tk.W)

        # — Show map
        ttk.Label(frm, text="Show map:")\
            .grid(row=3, column=0, sticky=tk.W, pady=(8,0))
        map_sub = ttk.Frame(frm)
        map_sub.grid(row=3, column=1, columnspan=4, sticky=tk.W, pady=(8,0))
        for txt, val in [
            ("Δ-contour","contour"),
            ("φ vs Pois","phi"),
            ("Δ>0 mask","mask"),
            ("Δ-heat"   ,"heat")
        ]:
            ttk.Radiobutton(
                map_sub, text=txt,
                variable=self.map_var, value=val
            ).pack(side=tk.LEFT, padx=8)

        # — μ/ν & λ readout
        self.coord_label = ttk.Label(
            frm, text="μ/ν = --   λ = --",
            font=("TkDefaultFont", 9, "italic")
        )
        self.coord_label.grid(row=2, column=3, columnspan=4, sticky=tk.W)

        # — Status line
        self.method_label = ttk.Label(
            frm, text="Using: Auto",
            font=("TkDefaultFont", 9, "italic")
        )
        self.method_label.grid(row=4, column=0, columnspan=8,
                               sticky=tk.W, pady=(5,0))

        # — Text‐box for values
        self.text_vals = tk.Text(
            frm, width=40, height=6,
            wrap=tk.NONE, font=("Courier", 8)
        )
        self.text_vals.grid(row=0, column=8, rowspan=3, padx=(10,0))


    def _build_canvas(self):
        # main two-column grid: left 1.45×, right 1.5×
        self.fig = Figure(figsize=(10,7), dpi=100)
        main_gs = GridSpec(
            1, 2, figure=self.fig,
            width_ratios=[1.45, 1.5],
            wspace=0.3
        )

        # left sub-grid (two rows, keep your [1.45,1.0] proportion)
        left_gs = GridSpecFromSubplotSpec(
            2, 1, subplot_spec=main_gs[0],
            height_ratios=[1.45, 1.0],
            hspace=0.3
        )
        self.ax_front = self.fig.add_subplot(left_gs[0])
        self.ax_map   = self.fig.add_subplot(left_gs[1])

        # right sub-grid (two rows, force equal 1:1 heights)
        right_gs = GridSpecFromSubplotSpec(
            2, 1, subplot_spec=main_gs[1],
            height_ratios=[1, 1],
            hspace=0.3
        )
        self.ax_full = self.fig.add_subplot(right_gs[0])
        self.ax_tail = self.fig.add_subplot(right_gs[1])

        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)


    def _on_run(self):
        mu        = self.mu_var.get()
        nu        = self.nu_var.get()
        lam       = self.lam_var.get()
        nb_states = self.nb_states_var.get()
        nb_hybrid = self.nb_hybrid_var.get()

        sel = self.override_combo.get()
        override = LABEL_TO_KEY.get(sel, None) if sel!="Auto" else None
        criterion = self.criterion_var.get()
        if override:
            criterion = "auto"

        try:
            cs = ClosureSelector(
                mu=mu, nu=nu, lam=lam,
                nb_states=nb_states,
                nb_hybrid=nb_hybrid
            )
            method_key, metrics, best_params = cs.select_and_run(
                criterion=criterion, override=override
            )
        except Exception as e:
            return messagebox.showerror("Selection error", str(e))

        runner = cs._methods[method_key]['run']
        p_master, p_closure = runner(
            mu, nu, lam, best_params,
            nb_states=nb_states, nb_hybrid=nb_hybrid
        )

        # clear everything
        for ax in (self.ax_front, self.ax_full, self.ax_map, self.ax_tail):
            ax.clear()
        self.text_vals.delete("1.0", tk.END)

        # ── print first 30 values ───────────────────────────────────
        self.text_vals.insert(
            tk.END,
            f"{'n':>3} {'Master':>10} {'Closure':>10} {'Diff':>10}\n"
        )
        for n in range(min(nb_states, 30)):
            m = p_master[n]
            c = p_closure[n]
            d = m - c
            self.text_vals.insert(
                tk.END,
                f"{n:3d} {m:10.3e} {c:10.3e} {d:10.3e}\n"
            )

        # ── decision‐region image (no overlay lines) ────────────────
        data_dir = os.path.join(os.path.dirname(__file__), "data")
        mapping  = {
            "contour":"contour.png",
            "phi":    "phi_vs_pois.png",
            "mask":   "mask.png",
            "heat":   "heat.png"
        }
        fullpath = os.path.join(data_dir, mapping[self.map_var.get()])
        arr      = np.array(Image.open(fullpath).convert("RGBA"))

        # crop white
        msk        = (arr[...,:3].sum(axis=2) < (255*3 - 1))
        rows,cols  = msk.any(axis=1), msk.any(axis=0)
        r0,r1      = np.where(rows)[0][[0,-1]]
        c0,c1      = np.where(cols)[0][[0,-1]]
        arr        = arr[r0:r1+1, c0:c1+1]

        self.ax_front.imshow(
            arr, origin='upper',
            aspect='equal', interpolation='nearest'
        )
        self.ax_front.axis('off')
        self.ax_front.set_title("Decision Region")

        # update μ/ν & λ readout
        self.coord_label.config(
            text=f"μ/ν = {mu/nu:.3f}   λ = {lam:.3f}"
        )

        # ── full distribution (top-right) ───────────────────────────
        xf   = np.arange(len(p_master))
        nice = METHOD_NAMES[method_key]
        self.ax_full.plot(xf, p_master,  'o--k', label="Master")
        self.ax_full.plot(xf, p_closure,'s--C1', label=nice)
        self.ax_full.set_title("Full distribution (n=0..)")
        self.ax_full.set_xlabel("n"); self.ax_full.set_ylabel("p(n)")
        self.ax_full.legend(frameon=False)

        # ── front (bottom-left) ─────────────────────────────────────
        fc = nb_hybrid - 2
        xs = np.arange(fc)
        self.ax_map.plot(xs, p_master[:fc],  'o--k', label="Master")
        self.ax_map.plot(xs, p_closure[:fc],'s--C1', label=nice)
        self.ax_map.set_title(f"Front (n=0..{fc-1})")
        self.ax_map.set_xlabel("n"); self.ax_map.set_ylabel("p(n)")
        self.ax_map.legend(frameon=False)

        # ── tail (bottom-right) ──────────────────────────────────────
        idx = np.arange(nb_hybrid-2, nb_states)
        self.ax_tail.plot(idx, p_master[nb_hybrid-2:],  'o--k', label="Master")
        self.ax_tail.plot(idx, p_closure[nb_hybrid-2:], 's--C1', label=nice)
        self.ax_tail.set_title(f"Tail (n={nb_hybrid-2}..)")
        self.ax_tail.set_xlabel("n"); self.ax_tail.set_ylabel("p(n)")
        self.ax_tail.legend(frameon=False)

        # ── overall title & status ───────────────────────────────────
        self.fig.suptitle(
            f"Method: {nice}  |  "
            f"RMSE_total={metrics['rmse_total']:.3e}  |  "
            f"RMSE_front={metrics['rmse_front']:.3e}  |  "
            f"RMSE_tail={metrics['rmse_tail']:.3e}",
            y=0.98
        )
        self.method_label.config(text=f"Using: {nice}")

        self.canvas.draw()


def main():
    app = ClosureGUI()
    app.mainloop()


if __name__ == "__main__":
    main()
