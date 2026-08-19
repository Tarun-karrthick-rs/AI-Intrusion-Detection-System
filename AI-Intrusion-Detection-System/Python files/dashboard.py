import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import time
import joblib
import numpy as np
import pandas as pd
import threading
from threading import Lock
from collections import defaultdict, Counter
from scapy.all import sniff, IP, TCP, UDP
import tkinter as tk
from tkinter import ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
model = joblib.load("lightgbm_ids_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")
NORMAL_CLASS = "Normal"
FEATURE_NAMES = [
    "Flow_Duration","Total_Fwd_Packets","Total_Bwd_Packets",
    "Total_Length_Fwd_Packets","Total_Length_Bwd_Packets",
    "Fwd_Packet_Length_Mean","Bwd_Packet_Length_Mean",
    "Flow_IAT_Mean","Fwd_IAT_Mean","Bwd_IAT_Mean",
    "Fwd_PSH_Flags","Bwd_PSH_Flags","Fwd_URG_Flags","Bwd_URG_Flags",
    "FIN_Flag_Count","SYN_Flag_Count","RST_Flag_Count",
    "ACK_Flag_Count","Protocol"
]
VAULT_DIR = "secure_vault"
os.makedirs(VAULT_DIR, exist_ok=True)
VAULT_FILE = os.path.join(VAULT_DIR, "attacks.log")
CSV_LOG_FILE = os.path.join(VAULT_DIR, "all_flows_log.csv")
if not os.path.exists(CSV_LOG_FILE):
    with open(CSV_LOG_FILE, "w") as f:
        f.write("Start Time,End Time,Source IP,Destination IP,Attack Type,Confidence,Duration(us),Action\n")
flows = defaultdict(lambda: {
    "start_time": None,
    "end_time": None,
    "fwd_packets": 0,
    "bwd_packets": 0,
    "fwd_bytes": 0,
    "bwd_bytes": 0,
    "flags": {"S":0,"A":0,"R":0,"F":0},
    "protocol": 0
})
flows_lock = Lock()
FLOW_TIMEOUT = 5
start_time_ids = time.time()
total_flows = 0
normal_flows = 0
attack_flows = 0
attacker_counter = Counter()
CLASS_NAMES = list(label_encoder.classes_)
NUM_CLASSES = len(CLASS_NAMES)
class_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
conf_matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
cm_lock = Lock()
root = tk.Tk()
root.title("AI-Based Intrusion Detection System – Dashboard")
root.geometry("1350x650")
summary = tk.Frame(root, pady=10)
summary.pack(fill=tk.X)
lbl_total = tk.Label(summary, text="Total Flows: 0", font=("Segoe UI", 11, "bold"))
lbl_normal = tk.Label(summary, text="Normal: 0", fg="green", font=("Segoe UI", 11, "bold"))
lbl_attack = tk.Label(summary, text="Attacks: 0", fg="red", font=("Segoe UI", 11, "bold"))
lbl_time = tk.Label(summary, text="Uptime: 0s", font=("Segoe UI", 11))
lbl_hotspot = tk.Label(summary, text="Hotspot IP: -", fg="darkred", font=("Segoe UI", 11, "bold"))
for w in (lbl_total, lbl_normal, lbl_attack, lbl_time, lbl_hotspot):
    w.pack(side=tk.LEFT, padx=20)
columns = (
    "Start Time","End Time","Source IP","Destination IP",
    "Attack Type","Confidence","Duration (µs)","Action"
)
tree = ttk.Treeview(root, columns=columns, show="headings", height=25)
for c in columns:
    tree.heading(c, text=c)
    tree.column(c, width=150)

tree.pack(fill=tk.BOTH, expand=True)
tree.tag_configure("normal", background="#e6ffed")
tree.tag_configure("attack", background="#ffe6e6")
cm_window = tk.Toplevel(root)
cm_window.title("Live Confusion Matrix (All Classes)")
cm_window.geometry("520x520")
fig, ax = plt.subplots(figsize=(5,5))
canvas = FigureCanvasTkAgg(fig, master=cm_window)
canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
def process_packet(pkt):
    if IP not in pkt:
        return
    if TCP in pkt:
        proto = 6
    elif UDP in pkt:
        proto = 17
    else:
        return

    key = (pkt[IP].src, pkt[IP].dst, proto)
    now = time.time()
    with flows_lock:
        flow = flows[key]
        if flow["start_time"] is None:
            flow["start_time"] = now
        flow["end_time"] = now
        flow["protocol"] = proto
        flow["fwd_packets"] += 1
        flow["fwd_bytes"] += len(pkt)
        if TCP in pkt:
            flags = pkt[TCP].flags
            if flags & 0x02: flow["flags"]["S"] += 1
            if flags & 0x10: flow["flags"]["A"] += 1
            if flags & 0x04: flow["flags"]["R"] += 1
            if flags & 0x01: flow["flags"]["F"] += 1
def build_features(flow):
    data = [[
        (flow["end_time"] - flow["start_time"]) * 1e6,
        flow["fwd_packets"], flow["bwd_packets"],
        flow["fwd_bytes"], flow["bwd_bytes"],
        flow["fwd_bytes"]/max(flow["fwd_packets"],1),
        flow["bwd_bytes"]/max(flow["bwd_packets"],1),
        0,0,0,0,0,0,0,
        flow["flags"]["F"],flow["flags"]["S"],
        flow["flags"]["R"],flow["flags"]["A"],
        flow["protocol"]
    ]]
    return pd.DataFrame(data, columns=FEATURE_NAMES)
def monitor_flows():
    global total_flows, normal_flows, attack_flows
    while True:
        time.sleep(2)
        now = time.time()
        expired = []
        with flows_lock:
            for key, flow in list(flows.items()):
                if flow["start_time"] and (now - flow["end_time"]) > FLOW_TIMEOUT:
                    total_flows += 1
                    X = build_features(flow)
                    probs = model.predict_proba(X)[0]
                    pred = np.argmax(probs)
                    label = label_encoder.inverse_transform([pred])[0]
                    conf = probs[pred]
                    true_label = NORMAL_CLASS if conf < 0.90 else label
                    if true_label not in class_to_idx:
                        true_label = NORMAL_CLASS
                    with cm_lock:
                        i = class_to_idx[true_label]
                        j = class_to_idx[label]
                        conf_matrix[i, j] += 1
                    src, dst = key[0], key[1]
                    start = time.strftime("%H:%M:%S", time.localtime(flow["start_time"]))
                    end = time.strftime("%H:%M:%S", time.localtime(flow["end_time"]))
                    duration = int((flow["end_time"] - flow["start_time"]) * 1e6)
                    if label == NORMAL_CLASS:
                        normal_flows += 1
                        action = "ACCEPTED"
                        tag = "normal"
                    else:
                        attack_flows += 1
                        attacker_counter[src] += 1
                        action = "QUARANTINED"
                        tag = "attack"
                        with open(VAULT_FILE, "a") as f:
     f.write(f"{start},{end},{src},{dst},{label},{conf:.2f},{duration}\n")
                    tree.insert("", tk.END,
                                values=(start,end,src,dst,label,f"{conf:.2f}",duration,action),
                                tags=(tag,))
                    with open(CSV_LOG_FILE, "a") as f: f.write(f"{start},{end},{src},{dst},{label},{conf:.4f},{duration},{action}\n")
                    expired.append(key)
            for k in expired:
                del flows[k]
        uptime = int(time.time() - start_time_ids)
        hotspot = attacker_counter.most_common(1)[0][0] if attacker_counter else "-"
        lbl_total.config(text=f"Total Flows: {total_flows}")
        lbl_normal.config(text=f"Normal: {normal_flows}")
        lbl_attack.config(text=f"Attacks: {attack_flows}")
        lbl_time.config(text=f"Uptime: {uptime}s")
        lbl_hotspot.config(text=f"Hotspot IP: {hotspot}")
def update_confusion_matrix():
    while True:
        time.sleep(3)
        with cm_lock:
            cm = conf_matrix.copy()
        ax.clear()
        ax.imshow(cm, cmap="Blues")
        ax.set_title("Live Confusion Matrix (All Classes)")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_yticks(range(NUM_CLASSES))
        ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
        ax.set_yticklabels(CLASS_NAMES)
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
        fig.tight_layout()
        canvas.draw()
print("🚀 IDS Dashboard Running (All Logs Saved to CSV)")
threading.Thread(target=monitor_flows, daemon=True).start()
threading.Thread(target=update_confusion_matrix, daemon=True).start()
threading.Thread(target=lambda: sniff(prn=process_packet, store=False), daemon=True).start()
root.mainloop()
