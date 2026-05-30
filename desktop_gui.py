import os
import sys
import json
import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox
import torch
import torch.nn.functional as F

# Add the parent directory to the path so we can import from script.gpt_model
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from gpt_model import GPTModel

class QuantumInferenceGUI:
    """
    High-fidelity, dark-themed Tkinter Desktop GUI for real-time, token-by-token
    constraints generation using our custom GPT models.
    """
    def __init__(self, root):
        self.root = root
        self.root.title("Qiskit Metal Architect - Desktop Inference Engine")
        self.root.geometry("850x650")
        self.root.minsize(750, 550)
        
        # Load Tokenizer
        try:
            from transformers import GPT2TokenizerFast as GPT2Tokenizer
        except ImportError:
            from transformers import GPT2Tokenizer
            
        self.tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # State variables
        self.model = None
        self.is_generating = False
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Setup modern dark styling
        self.setup_styles()
        self.build_ui()
        
        # Auto-detect and load default models
        self.scan_for_checkpoints()

    def setup_styles(self):
        # Configure Tkinter dark-mode palette
        self.bg_dark = "#0a0712"
        self.bg_card = "#141121"
        self.fg_light = "#f1ecf9"
        self.accent_pink = "#ff007f"
        self.accent_cyan = "#00f5d4"
        self.accent_purple = "#7b2cbf"
        self.border_color = "#2d2744"
        
        self.root.configure(bg=self.bg_dark)
        
        self.style = ttk.Style()
        self.style.theme_use('clam')
        
        # Configure styles
        self.style.configure(".", bg=self.bg_dark, foreground=self.fg_light, font=("Segoe UI", 10))
        self.style.configure("TFrame", background=self.bg_dark)
        self.style.configure("Card.TFrame", background=self.bg_card, borderwidth=1, relief="solid")
        
        self.style.configure("TLabel", background=self.bg_dark, foreground=self.fg_light)
        self.style.configure("Title.TLabel", background=self.bg_card, foreground=self.fg_light, font=("Segoe UI", 12, "bold"))
        self.style.configure("Header.TLabel", background=self.bg_dark, foreground=self.accent_cyan, font=("Segoe UI", 14, "bold"))
        
        self.style.configure("TButton", background=self.accent_purple, foreground="#ffffff", borderwidth=0, font=("Segoe UI", 10, "bold"), padding=8)
        self.style.map("TButton", background=[("active", "#9d4edd")])
        
        self.style.configure("Run.TButton", background=self.accent_pink, foreground="#ffffff", borderwidth=0, font=("Segoe UI", 11, "bold"), padding=10)
        self.style.map("Run.TButton", background=[("active", "#ff409f")])

    def build_ui(self):
        # 1. Main Header
        header_frame = ttk.Frame(self.root, style="TFrame")
        header_frame.pack(fill="x", padx=20, pady=15)
        
        title_lbl = ttk.Label(
            header_frame, 
            text="QUANTUM HARDWARE ARCHITECT - INFERENCE ENGINE", 
            style="Header.TLabel"
        )
        title_lbl.pack(side="left")
        
        self.status_indicator = tk.Label(
            header_frame, 
            text="MODEL OFFLINE", 
            bg=self.bg_dark, 
            fg=self.accent_pink, 
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=3,
            bd=1,
            relief="solid",
            highlightthickness=0
        )
        self.status_indicator.pack(side="right")
        
        # 2. Main split pane
        main_pane = ttk.Frame(self.root, style="TFrame")
        main_pane.pack(fill="both", expand=True, padx=20, pady=10)
        
        # Left Panel (Controls)
        left_panel = ttk.Frame(main_pane, style="TFrame", width=250)
        left_panel.pack(side="left", fill="y", padx=(0, 10))
        left_panel.pack_propagate(False)
        
        # Right Panel (Prompts & Generation)
        right_panel = ttk.Frame(main_pane, style="TFrame")
        right_panel.pack(side="right", fill="both", expand=True)
        
        # --- LEFT PANEL: CONTROLS ---
        # Card 1: Checkpoint Config
        cp_frame = ttk.Frame(left_panel, style="Card.TFrame")
        cp_frame.pack(fill="x", pady=(0, 10), ipady=5)
        
        cp_title = ttk.Label(cp_frame, text="Checkpoint Selection", style="Title.TLabel")
        cp_title.pack(anchor="w", padx=10, pady=5)
        
        self.model_choice = tk.StringVar()
        self.model_combo = ttk.Combobox(cp_frame, textvariable=self.model_choice, state="readonly")
        self.model_combo.pack(fill="x", padx=10, pady=5)
        
        self.btn_load = ttk.Button(cp_frame, text="Load Weights", command=self.load_selected_model)
        self.btn_load.pack(fill="x", padx=10, pady=5)
        
        # Card 2: Hyperparameters
        hp_frame = ttk.Frame(left_panel, style="Card.TFrame")
        hp_frame.pack(fill="both", expand=True, ipady=5)
        
        hp_title = ttk.Label(hp_frame, text="Generation Params", style="Title.TLabel")
        hp_title.pack(anchor="w", padx=10, pady=10)
        
        # Temperature Slider
        ttk.Label(hp_frame, text="Temperature (Scale)").pack(anchor="w", padx=10)
        self.temp_var = tk.DoubleVar(value=0.7)
        temp_scale = tk.Scale(
            hp_frame, from_=0.1, to=2.0, resolution=0.05, variable=self.temp_var, 
            orient="horizontal", bg=self.bg_card, fg=self.fg_light, 
            troughcolor=self.bg_dark, activebackground=self.accent_cyan, bd=0, highlightthickness=0
        )
        temp_scale.pack(fill="x", padx=10, pady=(0, 10))
        
        # Top-K Slider
        ttk.Label(hp_frame, text="Top-K Filter").pack(anchor="w", padx=10)
        self.topk_var = tk.IntVar(value=50)
        topk_scale = tk.Scale(
            hp_frame, from_=0, to=100, resolution=1, variable=self.topk_var, 
            orient="horizontal", bg=self.bg_card, fg=self.fg_light, 
            troughcolor=self.bg_dark, activebackground=self.accent_cyan, bd=0, highlightthickness=0
        )
        topk_scale.pack(fill="x", padx=10, pady=(0, 10))
        
        # Top-P Slider
        ttk.Label(hp_frame, text="Top-P (Nucleus)").pack(anchor="w", padx=10)
        self.topp_var = tk.DoubleVar(value=0.9)
        topp_scale = tk.Scale(
            hp_frame, from_=0.1, to=1.0, resolution=0.05, variable=self.topp_var, 
            orient="horizontal", bg=self.bg_card, fg=self.fg_light, 
            troughcolor=self.bg_dark, activebackground=self.accent_cyan, bd=0, highlightthickness=0
        )
        topp_scale.pack(fill="x", padx=10, pady=(0, 10))
        
        # Max Tokens
        ttk.Label(hp_frame, text="Max New Tokens").pack(anchor="w", padx=10)
        self.tokens_var = tk.IntVar(value=200)
        tokens_scale = tk.Scale(
            hp_frame, from_=10, to=500, resolution=10, variable=self.tokens_var, 
            orient="horizontal", bg=self.bg_card, fg=self.fg_light, 
            troughcolor=self.bg_dark, activebackground=self.accent_cyan, bd=0, highlightthickness=0
        )
        tokens_scale.pack(fill="x", padx=10, pady=(0, 10))
        
        # --- RIGHT PANEL: GENERATOR ---
        # Prompt Entry Card
        prompt_card = ttk.Frame(right_panel, style="Card.TFrame")
        prompt_card.pack(fill="x", pady=(0, 10), ipady=5)
        
        ttk.Label(prompt_card, text="Quantum Requirements Prompt", style="Title.TLabel").pack(anchor="w", padx=10, pady=5)
        
        self.prompt_entry = tk.Text(
            prompt_card, height=4, bg=self.bg_dark, fg=self.fg_light, 
            insertbackground="#ffffff", bd=1, relief="solid", font=("Segoe UI", 10)
        )
        self.prompt_entry.pack(fill="x", padx=10, pady=5)
        self.prompt_entry.insert(
            "1.0", 
            "Design a 27-qubit superconducting transmon grid layout with capacitive couplers and 120 us coherence times."
        )
        
        # Action button row
        act_row = ttk.Frame(right_panel, style="TFrame")
        act_row.pack(fill="x", pady=(0, 10))
        
        self.btn_generate = ttk.Button(act_row, text="Generate Constraints", style="Run.TButton", command=self.start_generation_thread)
        self.btn_generate.pack(side="left", fill="x", expand=True)
        
        self.btn_stop = ttk.Button(act_row, text="Stop Generation", command=self.stop_generation)
        self.btn_stop.pack(side="right", padx=(10, 0))
        self.btn_stop.configure(state="disabled")
        
        # Output Constraints Terminal Card
        out_card = ttk.Frame(right_panel, style="Card.TFrame")
        out_card.pack(fill="both", expand=True)
        
        ttk.Label(out_card, text="Real-Time Decoded Token Display", style="Title.TLabel").pack(anchor="w", padx=10, pady=5)
        
        # Text output area
        self.txt_output = tk.Text(
            out_card, bg=self.bg_dark, fg="#5cf2bd", 
            insertbackground="#ffffff", bd=0, font=("Consolas", 10),
            padx=10, pady=10
        )
        self.txt_output.pack(fill="both", expand=True, padx=1, pady=1)
        self.txt_output.configure(state="disabled")

    def scan_for_checkpoints(self):
        options = []
        
        # Common locations for our generated weights
        paths = [
            ("model/gpt-from-scratch/gpt_from_scratch_lite.pt", "Lite Model (5M SFT Adapter)"),
            ("model/gpt-from-scratch/gpt_from_scratch_final.pt", "Full Model (124M custom GPT)"),
            ("model/gpt-from-scratch/gpt_from_scratch_epoch_1.pt", "Custom GPT - Epoch 1"),
        ]
        
        self.checkpoints = {}
        for path, label in paths:
            if os.path.exists(path):
                self.checkpoints[label] = path
                options.append(label)
                
        # If no custom weights saved, add random initialized mode
        options.append("Demo Mode (Random weights)")
        self.model_combo['values'] = options
        self.model_combo.set(options[0])
        
    def load_selected_model(self):
        choice = self.model_choice.get()
        checkpoint_path = self.checkpoints.get(choice, None)
        
        self.btn_load.configure(state="disabled")
        self.status_indicator.configure(text="LOADING MODEL...", fg=self.accent_cyan)
        self.root.update_idletasks()
        
        def run_loader():
            try:
                # 1. Config based on weights type
                if choice == "Lite Model (5M SFT Adapter)":
                    n_layer = 3
                    n_head = 4
                    n_embd = 128
                    block_size = 128
                else: # Default 124.4M params architecture
                    n_layer = 12
                    n_head = 12
                    n_embd = 768
                    block_size = 512
                    
                model = GPTModel(
                    vocab_size=50257,
                    n_layer=n_layer,
                    n_head=n_head,
                    n_embd=n_embd,
                    block_size=block_size,
                    use_checkpointing=False
                )
                
                if checkpoint_path and os.path.exists(checkpoint_path):
                    state_dict = torch.load(checkpoint_path, map_location=self.device)
                    model.load_state_dict(state_dict)
                    
                model.to(self.device)
                model.eval()
                self.model = model
                
                # Update status safely in GUI thread
                self.root.after(0, lambda: self.on_load_success(choice))
            except Exception as e:
                self.root.after(0, lambda: self.on_load_error(str(e)))
                
        threading.Thread(target=run_loader, daemon=True).start()

    def on_load_success(self, choice):
        self.btn_load.configure(state="normal")
        self.status_indicator.configure(text=f"ONLINE ({choice.upper()})", fg=self.accent_cyan)
        messagebox.showinfo("Model Loaded", f"Successfully loaded checkpoint: {choice} on {self.device.upper()}")

    def on_load_error(self, err_msg):
        self.btn_load.configure(state="normal")
        self.status_indicator.configure(text="LOAD FAILED", fg=self.accent_pink)
        messagebox.showerror("Loading Error", f"Failed to initialize model: {err_msg}")

    def sample_tokens(self, logits, top_k, top_p, temp):
        logits = logits / max(1e-5, temp)
        
        if top_k > 0:
            indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
            logits[indices_to_remove] = float('-inf')
            
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            
            sorted_indices_to_remove = cum_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            logits[indices_to_remove] = float('-inf')
            
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        return next_token

    def start_generation_thread(self):
        prompt = self.prompt_entry.get("1.0", "end-1c").strip()
        if not prompt:
            messagebox.showwarning("Empty Prompt", "Please enter quantum requirements specification prompt first.")
            return
            
        if not self.model:
            messagebox.showwarning("Model Not Loaded", "Please load a checkpoint weights file first.")
            return
            
        self.is_generating = True
        self.btn_generate.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        
        # Clear output terminal
        self.txt_output.configure(state="normal")
        self.txt_output.delete("1.0", "end")
        self.txt_output.configure(state="disabled")
        
        # Start background worker
        threading.Thread(target=self.generate_tokens_stream, args=(prompt,), daemon=True).start()

    def generate_tokens_stream(self, prompt):
        temp = self.temp_var.get()
        top_k = self.topk_var.get()
        top_p = self.topp_var.get()
        max_new_tokens = self.tokens_var.get()
        
        # Format input string
        input_text = f"<|endoftext|>Prompt: {prompt}\nConstraints: "
        input_ids = self.tokenizer.encode(input_text, return_tensors="pt").to(self.device)
        
        context = input_ids
        
        for _ in range(max_new_tokens):
            if not self.is_generating:
                break
                
            # Crop to fit context block size
            if context.size(1) > self.model.block_size:
                x_input = context[:, -self.model.block_size:]
            else:
                x_input = context
                
            with torch.no_grad():
                logits, _ = self.model(x_input)
                
            next_token_logits = logits[0, -1, :]
            next_token = self.sample_tokens(
                next_token_logits.unsqueeze(0), 
                top_k=top_k, 
                top_p=top_p, 
                temp=temp
            )
            
            context = torch.cat((context, next_token), dim=1)
            
            # Decode and yield live
            decoded_char = self.tokenizer.decode(next_token[0], skip_special_tokens=True)
            self.root.after(0, self.append_generated_text, decoded_char)
            
            if next_token.item() == self.tokenizer.eos_token_id:
                break
                
            # Dynamic sleep to provide beautiful token-by-token visual typing effect
            time.sleep(0.01)
            
        self.root.after(0, self.on_generation_complete)

    def append_generated_text(self, text):
        self.txt_output.configure(state="normal")
        self.txt_output.insert("end", text)
        self.txt_output.see("end")
        self.txt_output.configure(state="disabled")

    def stop_generation(self):
        self.is_generating = False

    def on_generation_complete(self):
        self.is_generating = False
        self.btn_generate.configure(state="normal")
        self.btn_stop.configure(state="disabled")

if __name__ == "__main__":
    root = tk.Tk()
    app = QuantumInferenceGUI(root)
    root.mainloop()
