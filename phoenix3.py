import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random
import tkinter as tk
from tkinter import ttk, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ---------------------------
# Spectrum Setup
# ---------------------------
np.random.seed(42)
freqs = [900, 1800, 2100, 2300, 1500]  # MHz bands
live_data = pd.DataFrame(columns=["Time", "User", "Frequency"])

# ---------------------------
# RL Parameters
# ---------------------------
alpha = 0.5
gamma = 0.9
epsilon = 0.3
q_table = {}

def encode_state(alloc_counts):
    return tuple(alloc_counts[f] for f in freqs)

def init_alloc_counts():
    return {f: 0 for f in freqs}

def rl_allocate(users, counts=None):
    alloc = {}
    if counts is None:
        counts = init_alloc_counts()
    for u in users:
        state = encode_state(counts)
        if random.random() < epsilon or state not in q_table:
            f = random.choice(freqs)
        else:
            f_idx = np.argmax([q_table[state].get(f, 0) for f in freqs])
            f = freqs[f_idx]
        alloc[u] = f
        counts[f] += 1
        reward = -max(0, counts[f] - 1)
        if state not in q_table:
            q_table[state] = {}
        old_q = q_table[state].get(f, 0)
        next_state = encode_state(counts)
        next_max = max(q_table[next_state].values()) if next_state in q_table and q_table[next_state] else 0
        q_table[state][f] = old_q + alpha * (reward + gamma * next_max - old_q)
    return alloc

def calculate_metrics(allocation):
    freq_counts = {f: 0 for f in freqs}
    throughput = {f: 0 for f in freqs}
    for _, f in allocation.items():
        freq_counts[f] += 1
    for f, count in freq_counts.items():
        throughput[f] = 100 / (count if count > 0 else 1)
    avg_users = np.mean(list(freq_counts.values()))
    return freq_counts, throughput, avg_users

# ---------------------------
# GUI Class
# ---------------------------
class SpectrumGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("📡 RL Based Spectrum Allocation Dashboard")
        self.root.geometry("1400x800")  # landscape-friendly
        self.root.minsize(1100, 700)

        self.time_slot = 0
        self.auto_running = False
        self.users = [f"User{i+1}" for i in range(50)]  # default 50 users

        # ---------- Layout: left (controls+log) | right (plots) ----------
        left_frame = tk.Frame(root)
        left_frame.grid(row=0, column=0, sticky="nswe", padx=8, pady=8)

        right_frame = tk.Frame(root)
        right_frame.grid(row=0, column=1, sticky="nswe", padx=8, pady=8)

        # Responsive grid
        root.grid_columnconfigure(0, weight=1, uniform="group1")
        root.grid_columnconfigure(1, weight=2, uniform="group1")
        root.grid_rowconfigure(0, weight=1)

        # ---------- Controls (top of left) ----------
        control_frame = tk.Frame(left_frame)
        control_frame.pack(fill="x", pady=(4,8))

        tk.Label(control_frame, text="Number of Users:", font=("Arial", 10)).grid(row=0, column=0, padx=4, sticky="w")
        self.user_entry = ttk.Entry(control_frame, width=8)
        self.user_entry.insert(0, "50")
        self.user_entry.grid(row=0, column=1, padx=4)

        self.set_btn = ttk.Button(control_frame, text="✔ Apply", command=self.set_users)
        self.set_btn.grid(row=0, column=2, padx=4)

        self.start_btn = ttk.Button(control_frame, text="▶ Run Next", command=self.run_simulation)
        self.start_btn.grid(row=0, column=3, padx=6)

        self.auto_btn = ttk.Button(control_frame, text="⏱ Auto Run", command=self.start_auto_run)
        self.auto_btn.grid(row=1, column=1, padx=6)

        self.stop_btn = ttk.Button(control_frame, text="⛔ Stop", command=self.stop_auto_run)
        self.stop_btn.grid(row=1, column=2, padx=6)

        self.reset_btn = ttk.Button(control_frame, text="🔄 Reset", command=self.reset_simulation)
        self.reset_btn.grid(row=1, column=3, padx=6)

        # ---------- Info / Log (scrollable) ----------
        log_frame = tk.Frame(left_frame)
        log_frame.pack(fill="both", expand=True)

        self.info_text = tk.Text(log_frame, wrap="word", bg="#f5f5f5")
        self.info_text.pack(side="left", fill="both", expand=True)

        scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=self.info_text.yview)
        scrollbar.pack(side="right", fill="y")
        self.info_text['yscrollcommand'] = scrollbar.set

        # ---------- Plot area (right) ----------
        self.plot_frame = tk.Frame(right_frame, bg="white")
        self.plot_frame.pack(fill="both", expand=True)

        # Hook window close to save CSV
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def set_users(self):
        try:
            n = int(self.user_entry.get())
            if n <= 0:
                raise ValueError
            self.users = [f"User{i+1}" for i in range(n)]
            self.log_message(f"✔ Number of users set to {n}")
        except ValueError:
            messagebox.showerror("Invalid Input", "Please enter a positive integer for users.")

    def log_message(self, msg):
        self.info_text.insert(tk.END, msg + "\n")
        self.info_text.see(tk.END)

    def show_allocation_summary(self, allocation, title, show_up_to=15):
        self.log_message(f"\n{title}")
        freq_map = {f: [] for f in freqs}
        for u, f in allocation.items():
            freq_map[f].append(u)

        for f, users in freq_map.items():
            if users:
                shown = users[:show_up_to]
                extra = f" ... (+{len(users)-show_up_to} more)" if len(users) > show_up_to else ""
                self.log_message(f"  {f} MHz → {len(users)} users {shown}{extra}")
            else:
                self.log_message(f"  {f} MHz → 0 users []")

    def run_simulation(self):
        global live_data
        self.time_slot += 1
        t = self.time_slot

        # Log heading
        header = f"RL Based Spectrum Allocation – Time Slot {t}"
        self.log_message("\n" + "="*len(header))
        self.log_message(header)
        self.log_message("="*len(header))

        # Step 1: Random allocation (before)
        alloc_before = {u: random.choice(freqs) for u in self.users}
        before_counts, before_throughput, _ = calculate_metrics(alloc_before)
        avg_throughput_before = np.mean(list(before_throughput.values()))
        self.show_allocation_summary(alloc_before, "📡 BEFORE Allocation")

        # ---------------- Congestion Alert ----------------
        for f, count in before_counts.items():
            if count > 1:  # threshold for congestion
                self.log_message(f"⚠️ Congestion occurred on {f} MHz: {count} users")

        # Step 2: RL allocation (after)
        current_counts = {f: list(alloc_before.values()).count(f) for f in freqs}
        alloc_after = rl_allocate(self.users, counts=current_counts)
        after_counts, after_throughput, _ = calculate_metrics(alloc_after)
        avg_throughput_after = np.mean(list(after_throughput.values()))
        self.show_allocation_summary(alloc_after, "✅ AFTER Allocation")

        # Save results
        for u, f in alloc_after.items():
            live_data.loc[len(live_data)] = [t, u, f]

        # Average throughput log
        self.log_message(f"\n📊 Average Throughput Before: {avg_throughput_before:.2f}")
        self.log_message(f"📊 Average Throughput After : {avg_throughput_after:.2f}")

        # ------------------- PLOTTING -------------------
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)

        def add_labels(ax, bars, is_throughput=False):
            for bar in bars:
                val = f"{bar.get_height():.1f}" if is_throughput else str(int(bar.get_height()))
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.3,
                        val,
                        ha='center', fontsize=9, color="black", weight="bold")

        # colorful palettes
        colors_before = plt.cm.Reds(np.linspace(0.4, 0.9, len(freqs)))
        colors_after = plt.cm.Greens(np.linspace(0.4, 0.9, len(freqs)))
        colors_tb = plt.cm.Oranges(np.linspace(0.4, 0.9, len(freqs)))
        colors_ta = plt.cm.Blues(np.linspace(0.4, 0.9, len(freqs)))

        # Users Before
        bars1 = axes[0, 0].bar(freqs, [before_counts[f] for f in freqs], color=colors_before, edgecolor="black")
        axes[0, 0].set_title("Users Before")
        axes[0, 0].set_ylabel("Number of Users")
        axes[0, 0].grid(True, linestyle="--", alpha=0.6)
        add_labels(axes[0, 0], bars1)

        # Users After
        bars2 = axes[0, 1].bar(freqs, [after_counts[f] for f in freqs], color=colors_after, edgecolor="black")
        axes[0, 1].set_title("Users After")
        axes[0, 1].set_ylabel("Number of Users")
        axes[0, 1].grid(True, linestyle="--", alpha=0.6)
        add_labels(axes[0, 1], bars2)

        # Throughput Before
        bars3 = axes[1, 0].bar(freqs, [before_throughput[f] for f in freqs], color=colors_tb, edgecolor="black")
        axes[1, 0].set_title("Throughput Before")
        axes[1, 0].set_ylabel("Throughput (arb.units)")
        axes[1, 0].grid(True, linestyle="--", alpha=0.6)
        add_labels(axes[1, 0], bars3, True)

        # Throughput After
        bars4 = axes[1, 1].bar(freqs, [after_throughput[f] for f in freqs], color=colors_ta, edgecolor="black")
        axes[1, 1].set_title("Throughput After")
        axes[1, 1].set_ylabel("Throughput (arb.units)")
        axes[1, 1].grid(True, linestyle="--", alpha=0.6)
        add_labels(axes[1, 1], bars4, True)

        fig.suptitle(f"RL Based Spectrum Allocation – Time Slot {t}", fontsize=14, weight="bold", color="darkblue")
        fig.tight_layout(rect=[0, 0, 1, 0.96])

        # embed the matplotlib fig in Tkinter
        for widget in self.plot_frame.winfo_children():
            widget.destroy()

        canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

        # schedule next if auto-running
        if self.auto_running:
            self.root.after(1500, self.run_simulation)

    def start_auto_run(self):
        if not self.auto_running:
            self.auto_running = True
            self.log_message("⏱ Auto run started.")
            self.run_simulation()

    def stop_auto_run(self):
        if self.auto_running:
            self.auto_running = False
            self.log_message("⛔ Auto run stopped.")

    def reset_simulation(self):
        global live_data, q_table
        self.time_slot = 0
        live_data = pd.DataFrame(columns=["Time", "User", "Frequency"])
        q_table = {}
        self.info_text.delete(1.0, tk.END)
        for widget in self.plot_frame.winfo_children():
            widget.destroy()
        self.auto_running = False
        self.log_message("🔄 Simulation reset.")

    def on_closing(self):
        # save CSV and quit
        try:
            live_data.to_csv("live_spectrum_allocation_rl_gui.csv", index=False)
            print("💾 Full spectrum allocation log saved as live_spectrum_allocation_rl_gui.csv")
        except Exception as e:
            print("⚠️ Could not save CSV:", e)
        self.root.destroy()

# ---------------------------
# Run GUI
# ---------------------------
if __name__ == "__main__":
    root = tk.Tk()
    gui = SpectrumGUI(root)
    root.mainloop()
