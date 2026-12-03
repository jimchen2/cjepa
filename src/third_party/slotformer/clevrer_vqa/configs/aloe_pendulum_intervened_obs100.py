import os
from nerv.training import BaseParams

class SlotFormerParams(BaseParams):
    project = 'SlotFormer_Pendulum'
    gpus = 1
    max_epochs = 100
    eval_interval = 5
    save_epoch_end = True
    n_samples = 5
    lr = 1e-3
    warmup_steps_pct = 0.1

    dataset = 'clevrer_slots'
    data_root = '/home/jichen/Downloads/pendulum_output/aloe_data_intervened'
    slots_root = '/home/jichen/Downloads/pendulum_output/model/pendulum-videosaur-20261022-194905/extraction/rollout_pendulum_intervened_4slots_100k_obs100_lr0.0005_mask1.pkl'
    vocab_file = '/home/jichen/Downloads/pendulum_output/aloe_data_intervened/pendulum_vocab.json'
    n_sample_frames = 25
    slot_size = 128
    max_n_objects = 3  # MUST BE NUM_SLOTS - 1
    max_question_len = 30
    max_choice_len = 24
    shuffle_obj = False
    train_batch_size = 96
    val_batch_size = train_batch_size * 2
    num_workers = 4

    model = 'CLEVRERAloe'
    transformer_dict = dict(
        input_len=(max_n_objects + 1) * n_sample_frames + max_question_len + max_choice_len,
        input_dim=16,
        pos_enc='learnable',
        num_layers=12,
        num_heads=8,
        ffn_dim=512,
        norm_first=True,
        cls_mlp_size=128,
    )
    vision_dict = dict(vision_dim=slot_size)
    loss_dict = dict(use_mask_obj_loss=False)
    cls_answer_loss_w = 1.
    mc_answer_loss_w = 1.
    mask_obj_loss_w = 0.01
