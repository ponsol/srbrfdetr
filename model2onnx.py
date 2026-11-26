import os
from rfdetr import RFDETRMedium


PTH_PATH = 'srb_runs-rf_par_25_11_26/checkpoint_best_ema.pth'
PTH_PATH = 'srb_runs-rf-juan5/checkpoint_best_ema.pth'

MDIR = '~/srbwork/srb-aimodel/detr'
PTH_PATH = os.path.join(os.path.expanduser(MDIR), PTH_PATH)
OUT_DIR = os.path.join(os.path.dirname(PTH_PATH), 'onnx')

if __name__ == "__main__":
    print("Loading model via rfdetr...")
    model = RFDETRMedium(pretrain_weights=PTH_PATH, device="cpu")

    print("Exporting to ONNX...")
    model.export(output_dir=OUT_DIR)

    print(f"Saved: {os.path.join(OUT_DIR, 'inference_model.onnx')}")
