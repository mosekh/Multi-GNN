# This file has been modified by mosekh (December 2026).
# Original work: IBM Multi-GNN, https://github.com/IBM-Labs/Multi-GNN (Apache License 2.0).
# Changes (issue numbers refer to https://github.com/mosekh/Multi-GNN/issues):
# - Require --unique_name when a model is saved or loaded (#11).

import time
import logging
from util import create_parser, set_seed, logger_setup
from data_loading import get_data
from training import train_gnn
from inference import infer_gnn
import json

def main():
    parser = create_parser()
    args = parser.parse_args()

    if (args.save_model or args.finetune or args.inference) and not args.unique_name:
        parser.error("--unique_name NAME is required for --save_model, --finetune and --inference")

    with open('data_config.json', 'r') as config_file:
        data_config = json.load(config_file)

    # Setup logging
    logger_setup()

    #set seed
    set_seed(args.seed)

    #get data
    logging.info("Retrieving data")
    t1 = time.perf_counter()
    
    tr_data, val_data, te_data, tr_inds, val_inds, te_inds = get_data(args, data_config)
    
    t2 = time.perf_counter()
    logging.info(f"Retrieved data in {t2-t1:.2f}s")

    if not args.inference:
        #Training
        logging.info(f"Running Training")
        train_gnn(tr_data, val_data, te_data, tr_inds, val_inds, te_inds, args, data_config)
    else:
        #Inference
        logging.info(f"Running Inference")
        infer_gnn(tr_data, val_data, te_data, tr_inds, val_inds, te_inds, args, data_config)

if __name__ == "__main__":
    main()
