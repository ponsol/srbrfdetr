from rfdetr import RFDETRNano
from rfdetr import RFDETRMedium
from rfdetr.models import MODEL_DEFAULTS
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))


RUN_DIR = "srb_runs-rf-test"
DATA_DIR="srbdatasynth.1000/images"

EPOCHS = 30
LR = 5.0E-5
RESUME = None


if __name__ == "__main__":

    if ( len(sys.argv) > 1 ):
         if( sys.argv[1] == 'resume' ):
            RESUME=f"{RUN_DIR}/last.ckpt"
         else:
            print ( f"Argument {sys.argv[1]} unknown")
            sys.exit(9)


    if ( RESUME ):
        print ( f"Resuming from: {RESUME}")
        #model = RFDETRNano(pretrain_weights=None)  
        model = RFDETRMedium(pretrain_weights=None)  
    else:
        #model = RFDETRNano()  
        model = RFDETRMedium()  

    cfg = model.get_train_config(
    #model.train(
        dataset_dir=DATA_DIR, 
        epochs=EPOCHS,
        lr=LR,
        lr_encoder=LR/2.5,
        lr_scheduler="cosine", #default =step, cosine
        warmup_epochs=5,       #default=0
        weight_decay=0.02,     #default=0.02
        optimizer="adamw",     #default=adamw
        multi_scale=True,       #default=True
        expanded_scales=False,  #default = False,
        use_ema=True,   #default = True
        early_stopping=True,
        ema_decay=0.998,  #default = 0.993
        batch_size=4,
        grad_accum_steps=4,  # keep batch_size * grad_accum_steps ≈ 16
        resume=RESUME,
        output_dir=RUN_DIR,
        eval_base_model=True,
        seed=42,    #seed
        num_workers=2,
    )

    #para imprimir config
    for name, value in cfg.model_dump().items():
        print(f"{name:35s} {value}")
