from pathlib import Path
from gpudrive.env.dataset import SceneDataLoader


def make_data_loader(
    root:Path,
    batch_size:int,
    dataset_size:int,
    sample_with_replacement:bool=False,
    seed:int=42,
    shuffle:bool=True,
) -> SceneDataLoader:
    """Create a SceneDataLoader with the given parameters.
    Args:
        root (Path): Root directory of the dataset.
        batch_size (int): Number of scenes per batch usually = num_envs.
        dataset_size (int): Total number of scenes in the dataset.
        sample_with_replacement (bool): Whether to sample scenes with replacement.
    Returns:
        SceneDataLoader: The created data loader.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    data_loader = SceneDataLoader(
        root=root,
        batch_size=batch_size,
        dataset_size=dataset_size,
        sample_with_replacement=sample_with_replacement,
        seed=seed,
        shuffle=shuffle,
    )
    return data_loader



