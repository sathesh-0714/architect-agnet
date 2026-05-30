import os
import json
import argparse
from script.architect_agent import ArchitectAgent
from script.rag_engine import RAGEngine
from script.layout_agent import LayoutAgent

class PipelineCompiler:
    """
    End-to-End Multi-Agent Pipeline Compiler for the Qiskit Metal Mental Physics System.
    Connects:
      - Stage 1: Architect Agent (Constraint Understanding)
      - Stage 2: RAG Engine (Materials & Physics Retrieval)
      - Stage 4: Layout Agent (Qiskit Metal Code Generation)
    Outputs fully valid Qiskit Metal Python scripts from natural language prompts.
    """
    
    def __init__(self, use_llm=False):
        self.architect = ArchitectAgent(use_llm=use_llm)
        self.rag = RAGEngine()
        self.layout = LayoutAgent()

    def compile(self, prompt: str, output_dir: str = "data") -> dict:
        print("=" * 80)
        print("QISKIT METAL MENTAL PHYSICS - END-TO-END PIPELINE COMPILER")
        print("=" * 80)
        print(f"User Request: '{prompt}'")
        print("-" * 80)

        # STAGE 1: Extract Constraints & Search Queries
        print("STAGE 1: Executing Architect Agent (Requirements Understanding)...")
        stage1_output = self.architect.process(prompt)
        print("Stage 1 complete! Structured constraints extracted.")

        # STAGE 2: Retrieve Design Rules (Hybrid RAG)
        print("STAGE 2: Executing Hybrid RAG Engine (Materials & Physics Retrieval)...")
        retrieved_chunks = self.rag.retrieve(stage1_output)
        print(f"Stage 2 complete! Retrieved {len(retrieved_chunks)} critical design rules.")

        # STAGE 4: Synthesize Qiskit Metal Code
        print("STAGE 4: Executing Layout Agent (Qiskit Metal Code Synthesis)...")
        generated_code = self.layout.synthesize_code(stage1_output, retrieved_chunks)
        print("Stage 4 complete! Executable Python code synthesized.")

        # Write output files
        os.makedirs(output_dir, exist_ok=True)
        code_filepath = os.path.join(output_dir, "generated_qiskit_metal_design.py")
        with open(code_filepath, "w", encoding="utf-8") as f:
            f.write(generated_code)
            
        specs_filepath = os.path.join(output_dir, "design_specifications.json")
        with open(specs_filepath, "w", encoding="utf-8") as f:
            json.dump({
                "prompt": prompt,
                "constraints": stage1_output,
                "rag_rules": retrieved_chunks
            }, f, indent=2)

        print("-" * 80)
        print("PIPELINE COMPILATION SUCCESSFUL!")
        print(f"Generated Qiskit Metal Script : {code_filepath}")
        print(f"Generated Design Specifications: {specs_filepath}")
        print("=" * 80)

        return {
            "status": "SUCCESS",
            "code_path": code_filepath,
            "specs_path": specs_filepath,
            "constraints": stage1_output,
            "retrieved_rules": retrieved_chunks,
            "code": generated_code
        }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="End-to-End Qiskit Metal Pipeline Compiler")
    parser.add_argument("--prompt", type=str, default="Design a 27-qubit superconducting chip with heavy-hex layout and 150us T1 times", help="User design prompt")
    args = parser.parse_args()
    
    compiler = PipelineCompiler(use_llm=False)
    compiler.compile(args.prompt)
