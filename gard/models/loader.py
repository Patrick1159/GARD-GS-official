"""Open a model file of either supported type."""
from typing import Optional, Union

from gard.core.gaussian import Gaussian
from gard.models.citygaussianv2 import CityGaussianV2

MODEL_TYPES = ('3dgs', 'citygaussianv2')


def load_model(path: str, model_type: str = '3dgs',
               transform: Optional[str] = None
               ) -> Union[Gaussian, CityGaussianV2]:
    if model_type == '3dgs':
        return Gaussian.load(path)
    if model_type == 'citygaussianv2':
        if transform is None:
            raise SystemExit('--model-type citygaussianv2 needs --transform')
        return CityGaussianV2(path, transform)
    raise ValueError(f'unknown model type {model_type!r}')
