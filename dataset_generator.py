import os
import json
import random

class DatasetGenerator:
    """
    Synthesizes a high-quality 1,000+ row dataset of Prompt -> Aligned JSON output pairs
    representing diverse quantum computing requests. Used to fine-tune the lora-architect adapter.
    """
    
    def __init__(self):
        self.technologies = ["superconducting", "trapped-ion", "neutral-atom"]
        
        self.topologies = {
            "superconducting": ["heavy-hex", "2d-grid", "ring", "star"],
            "trapped-ion": ["linear-chain", "shuttling-junction"],
            "neutral-atom": ["2d-grid-rydberg", "triangular-lattice"]
        }

        self.decoders = ["minimum_weight_perfect_matching", "union_find", "neural_network_decoder"]

        # Prompts to target
        self.domains = [
            "fault_tolerant_quantum_program_generation",
            "multi_agent_llm_quantum_code_generation_for_machine_learning",
            "LLM-assisted multi-agent quantum program generation framework",
            "post-quantum cryptography",
            "molecular_energy_simulation_drug_discovery",
            "quantum_machine_learning_benchmarking",
            "vehicle_routing_problem_optimization"
        ]

    def generate_row(self) -> dict:
        tech = random.choice(self.technologies)
        topology = random.choice(self.topologies[tech])
        domain = random.choice(self.domains)
        
        # Qubit counts matching the style of the user examples
        qubit_choice = random.choice([5, 12, 27, 49, 72, 127, 512, 1024, "variable", "1000+"])
        if qubit_choice == "1000+":
            qubit_count = "1000+ physical qubits (encoding approximately 10-20 logical qubits via surface codes, with each logical qubit requiring ~50-100 physical qubits for adequate error suppression)"
        elif qubit_choice == "variable":
            qubit_count = "variable, dependent on target circuit complexity (typically 2-10 qubits for benchmark tasks)"
        else:
            qubit_count = qubit_choice

        # Topology description matching style
        if topology == "heavy-hex" and random.random() > 0.5:
            topology_desc = "heavy-hex lattice topology optimized for reduced two-qubit gate error rates, supporting IBM Eagle-class processor connectivity maps suitable for LLM-generated circuit transpilation"
        elif topology == "2d-grid" and random.random() > 0.5:
            topology_desc = "2D surface code lattice with nearest-neighbor connectivity, data qubits and ancilla qubits arranged in a checkerboard pattern for X and Z parity checks"
        else:
            topology_desc = topology

        # Error correction description matching style
        if random.random() > 0.5:
            error_correction = {
                "scheme": "surface_code",
                "code_distance": random.choice([3, 5, 7]),
                "decoder": random.choice(self.decoders),
                "logical_qubits": random.randint(2, 16),
                "ancilla_qubits": random.randint(20, 200),
                "error_prediction": "ai_assisted_multipass_inference"
            }
        else:
            error_correction = f"surface code error correction with logical qubit encoding using distance-{random.choice([3, 5])} patches, supplemented by real-time syndrome decoding compatible with automated circuit generation pipelines"

        # Target Application description matching style
        if "machine_learning" in domain:
            target_application = "multi_agent_llm_quantum_code_generation_for_machine_learning"
            prompt = f"I'm researching how multi-agent large language models can be used to automate quantum code generation for machine learning applications. Can you help me design a {tech} system configuration with {qubit_choice} qubits that would support this kind of AI-driven quantum programming workflow?"
        elif "cryptography" in domain:
            target_application = "post-quantum cryptography"
            prompt = f"I need to build a fault-tolerant quantum system for cryptography applications on a {tech} chip with {qubit_choice} qubits. Can you help me design a multi-agent quantum code generation framework that produces error-corrected quantum circuits?"
        elif "drug_discovery" in domain:
            target_application = "molecular_energy_simulation_drug_discovery"
            prompt = f"I want to build a fault-tolerant quantum system for simulating molecular energetics in drug discovery using a {qubit_choice}-qubit {tech} processor. The system should handle complex error correction and be scalable. Can you recommend an architecture?"
        elif "routing" in domain:
            target_application = "vehicle routing problem optimization using QAOA variational ansatz with classical-quantum hybrid feedback loop for last-mile delivery scheduling"
            prompt = f"I'm working on a quantum system for optimization problems. Can you help me design a vehicle routing solver with a {qubit_choice}-qubit {topology} layout using QAOA?"
        else:
            target_application = {
                "domain": "fault_tolerant_quantum_program_generation",
                "framework": "multi_agent_llm_code_synthesis",
                "techniques": ["structured_chain_of_thought", "retrieval_augmented_generation", "semantic_analysis"],
                "algorithms": ["quantum_fourier_transform", "grovers_search", "variational_quantum_eigensolver"],
                "language_targets": ["qiskit", "cirq"]
            }
            prompt = f"I'm working on automated quantum program generation using LLMs. Can you help me design a {tech} system configuration using {qubit_choice} qubits arranged in a {topology} topology that supports fault-tolerant code generation with error correction?"

        # Search queries list matching style
        search_queries = [
            f"multi-agent large language models quantum code generation {tech}",
            f"{topology} topology qubit connectivity quantum AI systems",
            "surface code error correction quantum workloads",
            "LLM automated quantum programming frameworks",
            f"quantum program verification multi-agent workflow {domain}"
        ]

        # Combine into exactly the target aligned schema
        constraints = {
            "qubit_count": qubit_count,
            "topology": topology_desc,
            "error_correction": error_correction,
            "target_application": target_application,
            "search_queries": search_queries
        }

        # Return standard format for training (LLaMA/PEFT style)
        instruction = f"Prompt: {prompt}\nExtract the physical quantum hardware constraints in structured JSON format."
        response_text = json.dumps(constraints, indent=2)

        return {
            "prompt": prompt,
            "constraints": constraints,
            "training_format": {
                "messages": [
                    {"role": "system", "content": "You are the Architect Agent that extracts quantum hardware constraints from natural language."},
                    {"role": "user", "content": instruction},
                    {"role": "assistant", "content": response_text}
                ]
            }
        }

    def generate_dataset(self, num_rows: int = 1000, output_dir: str = "data") -> str:
        """
        Generates num_rows row dataset and writes to data/dataset_1000_architect.jsonl
        """
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, "dataset_1000_architect.jsonl")
        
        with open(filepath, "w", encoding="utf-8") as f:
            for _ in range(num_rows):
                row = self.generate_row()
                line = {
                    "text": f"<s>[INST] Prompt: {row['prompt']} [/INST] Constraints: {json.dumps(row['constraints'])} </s>",
                    "prompt": row['prompt'],
                    "constraints": row['constraints'],
                    "chat_format": row['training_format']
                }
                f.write(json.dumps(line) + "\n")
                
        print(f"Successfully generated {num_rows} training rows at {filepath}")
        return filepath

if __name__ == "__main__":
    generator = DatasetGenerator()
    generator.generate_dataset(1000, "data")
