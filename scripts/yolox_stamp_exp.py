from __future__ import annotations

from yolox.exp import Exp as MyExp


class Exp(MyExp):
    def __init__(self) -> None:
        super().__init__()
        self.num_classes = 1
        self.depth = 0.33
        self.width = 0.50
        self.exp_name = "stamp_yolox_s_initial"

        self.data_dir = "dataset/stamp_detection_yolox"
        self.train_ann = "instances_train2017.json"
        self.val_ann = "instances_val2017.json"

        self.input_size = (640, 640)
        self.test_size = (640, 640)
        self.random_size = (14, 26)
        self.max_epoch = 20
        self.data_num_workers = 2
        self.eval_interval = 5
        self.print_interval = 10
        self.no_aug_epochs = 5
        self.basic_lr_per_img = 0.01 / 64.0
