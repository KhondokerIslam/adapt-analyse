import argparse

import pandas as pd
import torch

from utils import (
    load_extraction_model_and_tokenizer,
    load_messages_from_row,
    extract_full_hidden_states_for_row,
    save_hidden_states,
)


def extract_save(
    model_name: str,
    read_dir: str,
    save_dir: str,
    adapt_method: str,
    lora_path: str = None,
    vector_path: str = None,
    debug: bool = False,
    positions: str = "every_token",
):
    df = pd.read_csv(read_dir)
    if debug:
        df = df.head(3)

    model, tokenizer = load_extraction_model_and_tokenizer(
        model_name, adapt_method, lora_path=lora_path
    )

    steering = None
    if adapt_method.split("/")[0] == "steer":      # also steer/<tag>
        if not vector_path:
            raise ValueError("steering vectors are required to extract a steered condition")
        # Lazy import: only needed for this branch, and steer.py pulls in
        # prompt.py / multi_layer_steering.py, which shouldn't need to be
        # importable for prompt/icl/lora runs.
        from steer import get_coeff_for_model

        vectors = torch.load(vector_path, map_location="cpu")
        coeff = get_coeff_for_model(model_name)
        steering = {"vectors": vectors, "coeff": coeff, "positions": positions}
        print(f"Loaded steering vectors from {vector_path} "
              f"(coeff={coeff}, shape={tuple(vectors.shape)}, positions={positions})")

    per_row = []       # list of (hidden_states, response_token_ids)
    kept_indices = []
    skipped = 0

    for idx, row in df.iterrows():
        response = row.get("response")
        if response is None or (isinstance(response, float) and pd.isna(response)) or not str(response).strip():
            skipped += 1
            continue

        messages = load_messages_from_row(row, adapt_method)
        result = extract_full_hidden_states_for_row(
            model, tokenizer, messages, str(response), steering=steering
        )
        if result is None:
            skipped += 1
            continue

        per_row.append(result)
        kept_indices.append(idx)

    if not per_row:
        raise RuntimeError(f"No usable rows found in {read_dir} (skipped {skipped}).")

    kept_rows = df.loc[kept_indices]

    out_dir = save_hidden_states(
        per_row=per_row,
        kept_rows=kept_rows,
        save_dir=save_dir,
        model_name=model_name,
        adapt_method=adapt_method,
        tokenizer=tokenizer,
    )

    lengths = [hs.shape[1] for hs, _ in per_row]
    print(f"Extracted hidden states for {len(kept_indices)}/{len(df)} rows "
          f"(skipped {skipped}). Response lengths: min={min(lengths)}, max={max(lengths)}. "
          f"Saved to {out_dir}")

    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extracting Hidden State for Different Adapt Method For Different Model")
    parser.add_argument("--adapt_method", type=str, required=True, choices=["base", "prompt", "icl", "steer", "lora"],
                         help="Choose Between: prompt, icl, steer, lora")
    parser.add_argument("--model_name", type=str, required=True, help="The name of the model to extract hidden states")
    parser.add_argument("--read_dir", type=str, default=None)
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--lora_path", type=str, default=None,
                         help="Required when --adapt_method lora: the same path passed to "
                              "lora.py's --lora_path for this run (training.py output_dir "
                              "or a Hub LoRA repo id), so the exact adapter that generated "
                              "the responses gets merged in before extraction.")
    parser.add_argument("--vector_path", type=str, default=None,
                         help="Only for --adapt_method steer: path to the (num_layers+1, "
                              "hidden_size) steering vectors steer.py used for this model "
                              "(response_avg_diff_incremental.pt).")

    parser.add_argument("--debug", action="store_true", help="Run a quick test on 3 rows")

    args = parser.parse_args()

    if args.read_dir is None:
        args.read_dir = f"eval/{args.adapt_method}/{args.model_name}.csv"

    if args.save_dir is None:
        args.save_dir = f"hidden_states/{args.adapt_method}/{args.model_name}"

    if args.adapt_method == "lora" and not args.lora_path:
        parser.error("--lora_path is required when --adapt_method lora")

    if args.adapt_method.split("/")[0] == "steer" and args.vector_path is None:
        parser.error("--vector_path is required for steered conditions (the file the responses were generated with)")

    out_dir = extract_save(
        model_name=args.model_name,
        read_dir=args.read_dir,
        save_dir=args.save_dir,
        adapt_method=args.adapt_method,
        lora_path=args.lora_path,
        vector_path=args.vector_path,
        debug=args.debug,
    )
