"""CPU-адаптер официального MUSIQ SPAQ SavedModel для качества изображения."""

from __future__ import annotations

from pathlib import Path


class MusiqSpaq:
    """Один раз загрузить SavedModel и оценивать байты JPEG/PNG без ресайза."""

    def __init__(self, model_dir: Path):
        """Открыть локальную сигнатуру `serving_default` с одним score."""
        if not (model_dir / "saved_model.pb").is_file():
            raise FileNotFoundError(model_dir / "saved_model.pb")
        import tensorflow as tf

        self.tf = tf
        self.function = tf.saved_model.load(str(model_dir)).signatures["serving_default"]

    def score_bytes(self, encoded: bytes) -> float:
        """Вернуть авторский SPAQ score из закодированного RGB-файла.

        Вход — полные байты JPEG/PNG; декодирование и многомасштабную
        предобработку выполняет SavedModel. Выход — безразмерная оценка
        качества изображения, не мера точности локализации.
        """
        if not encoded:
            raise ValueError("Пустое изображение")
        value = self.function(image_bytes_tensor=self.tf.constant(encoded))["output_0"]
        return float(value.numpy())

    def score_file(self, path: Path) -> float:
        """Прочитать PNG/JPEG и вернуть score без изменения изображения."""
        return self.score_bytes(path.read_bytes())
