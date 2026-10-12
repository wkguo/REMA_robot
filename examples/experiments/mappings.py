from experiments.static_tube_insert.config import TrainConfig as StaticTubeInsertTrainConfig
from experiments.tube_insert.config import TrainConfig as TubeInsertTrainConfig
from experiments.fold_towel.config import TrainConfig as FoldTowelTrainConfig

CONFIG_MAPPING = {
    "static_tube_insert": StaticTubeInsertTrainConfig,
    "tube_insert": TubeInsertTrainConfig,
    "fold_towel": FoldTowelTrainConfig,
}
