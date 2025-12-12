# translate_fixed.py
from pathlib import Path
from configure import get_config, latest_weights_file_path
from model import build_transformer
from tokenizers import Tokenizer
from datasets import load_dataset
from dataset import BilingualDataset
import torch
import sys

def safe_load_state(model, state):
    if isinstance(state, dict) and ("model_state_dict" in state or "state_dict" in state):
        sd = state.get("model_state_dict", state.get("state_dict", state))
    elif isinstance(state, dict) and all(isinstance(v, torch.Tensor) for v in state.values()):
        sd = state
    else:
        sd = state

    new_sd = {}
    for k, v in sd.items():
        nk = k.replace("module.", "") if k.startswith("module.") else k
        new_sd[nk] = v
    model.load_state_dict(new_sd, strict=False)

def translate(sentence: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    config = get_config()

    tokenizer_src_path = Path(config['tokenizer_file'].format(config['lang_src']))
    tokenizer_tgt_path = Path(config['tokenizer_file'].format(config['lang_tgt']))
    assert tokenizer_src_path.exists(), f"Source tokenizer not found: {tokenizer_src_path}"
    assert tokenizer_tgt_path.exists(), f"Target tokenizer not found: {tokenizer_tgt_path}"

    tokenizer_src = Tokenizer.from_file(str(tokenizer_src_path))
    tokenizer_tgt = Tokenizer.from_file(str(tokenizer_tgt_path))

    model = build_transformer(
        tokenizer_src.get_vocab_size(),
        tokenizer_tgt.get_vocab_size(),
        config["seq_len"],
        config["seq_len"],
        d_model=config['d_model']
    ).to(device)

    model_filename = latest_weights_file_path(config)
    assert model_filename is not None, "No weights found"
    state = torch.load(model_filename, map_location=device)
    safe_load_state(model, state)
    model.eval()
    print("Loaded weights from", model_filename)

    label = ""
    idx = None
    if isinstance(sentence, int) or (isinstance(sentence, str) and sentence.isdigit()):
        idx = int(sentence)
        ds = load_dataset(config['datasource'], f"{config['lang_src']}-{config['lang_tgt']}", split='all')
        ds = BilingualDataset(ds, tokenizer_src, tokenizer_tgt, config['lang_src'], config['lang_tgt'], config['seq_len'])
        sentence = ds[idx]['src_text']
        label = ds[idx]['tgt_text']

    seq_len = config['seq_len']

    enc = tokenizer_src.encode(sentence)
    src_ids = enc.ids  # list of ints

    max_src = seq_len - 2
    if len(src_ids) > max_src:
        src_ids = src_ids[:max_src]

    # special tokens (ensure they exist in your tokenizer)
    sos_id_src = tokenizer_src.token_to_id('[SOS]')
    eos_id_src = tokenizer_src.token_to_id('[EOS]')
    pad_id_src = tokenizer_src.token_to_id('[PAD]')

    # Build source tensor with batch dim
    src_tensor = torch.tensor(
        [ [sos_id_src] + src_ids + [eos_id_src] + [pad_id_src] * (seq_len - len(src_ids) - 2) ],
        dtype=torch.long, device=device
    )

    source_mask = (src_tensor != pad_id_src).unsqueeze(1).int().to(device)

    with torch.no_grad():
        encoder_output = model.encode(src_tensor, source_mask)

        sos_id_tgt = tokenizer_tgt.token_to_id('[SOS]')
        eos_id_tgt = tokenizer_tgt.token_to_id('[EOS]')
        pad_id_tgt = tokenizer_tgt.token_to_id('[PAD]')

        decoder_input = torch.tensor([[sos_id_tgt]], dtype=torch.long, device=device)

        # PRINT HEADERS: GERMAN / EXPECTED (if available)
        # Aligning for readability
        if idx is not None:
            print(f"{'GERMAN:':>12}  {sentence}")
            print(f"{'EXPECTED:':>12}  {label}")
        else:
            print(f"{'GERMAN:':>12}  {sentence}")

        # Generation loop
        print(f"{'PREDICTED:':>12}  ", end='')

        generated_ids = []

        for step in range(seq_len - 1):
            tgt_len = decoder_input.size(1)
            decoder_mask = torch.triu(torch.ones((1, tgt_len, tgt_len), device=device), diagonal=1).int()

            out = model.decode(encoder_output, source_mask, decoder_input, decoder_mask)
            logits = model.project(out[:, -1, :])
            next_word = torch.argmax(logits, dim=-1)
            next_id = int(next_word.item())

            # append and expand decoder input
            generated_ids.append(next_id)
            decoder_input = torch.cat([decoder_input, torch.tensor([[next_id]], device=device)], dim=1)

            # optional token-by-token print (keeps user feedback)
            try:
                token_text = tokenizer_tgt.decode([next_id])
            except Exception:
                token_text = str(next_id)
            print(token_text, end=' ')

            if next_id == eos_id_tgt:
                break

        print()  # newline after predicted tokens

        # Final decoded prediction (cleaned)
        try:
            full = tokenizer_tgt.decode(generated_ids)
        except Exception:
            full = " ".join(str(i) for i in generated_ids)

        full = full.replace('[SOS]', '').replace('[EOS]', '').strip()

        # Final summary line
        print(f"=> FINAL: {full}")
        return full

if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "Aufmerksamkeit ist alles, was du brauchst"
    try:
        arg_int = int(arg)
        out = translate(arg_int)
    except Exception:
        out = translate(arg)


