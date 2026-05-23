"""Build ONNX subgraph fragments from LoRA adapters for mobile execution."""

import io
from typing import Tuple

import numpy as np
import onnx
import torch
import torch.nn as nn
from onnx import helper


class LoRAFragmentBuilder:
    """Exports a LoRA linear layer to ONNX for mobile execution."""

    def __init__(self, rank: int = 4, alpha: float = 16.0):
        """Initialize builder with LoRA hyperparameters.

        Args:
            rank: LoRA rank (default 4)
            alpha: LoRA scaling factor (default 16.0, scale = alpha/rank)
        """
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank

    def build_lora_onnx_fragment(
        self,
        in_features: int,
        out_features: int,
        w_down: np.ndarray,
        w_up: np.ndarray,
    ) -> onnx.ModelProto:
        """Create ONNX model for LoRA forward pass: y = x @ W_down @ W_up * scale.

        Args:
            in_features: Input dimension
            out_features: Output dimension
            w_down: Down-projection weights [in_features, rank]
            w_up: Up-projection weights [rank, out_features]

        Returns:
            ONNX model proto
        """
        # Create graph inputs/outputs
        x_input = helper.make_tensor_value_info(
            "x", onnx.TensorProto.FLOAT, [None, in_features]
        )
        y_output = helper.make_tensor_value_info(
            "y", onnx.TensorProto.FLOAT, [None, out_features]
        )

        # Initialize weights as constants in the graph
        w_down_tensor = helper.make_tensor(
            name="w_down",
            data_type=onnx.TensorProto.FLOAT,
            dims=[in_features, self.rank],
            vals=w_down.astype(np.float32).tobytes(),
            raw=True,
        )
        w_up_tensor = helper.make_tensor(
            name="w_up",
            data_type=onnx.TensorProto.FLOAT,
            dims=[self.rank, out_features],
            vals=w_up.astype(np.float32).tobytes(),
            raw=True,
        )
        scale_tensor = helper.make_tensor(
            name="scale",
            data_type=onnx.TensorProto.FLOAT,
            dims=[],
            vals=np.array(self.scale, dtype=np.float32).tobytes(),
            raw=True,
        )

        # Build computation graph: x @ w_down @ w_up * scale
        matmul1 = helper.make_node(
            "MatMul", inputs=["x", "w_down"], outputs=["intermediate"]
        )
        matmul2 = helper.make_node(
            "MatMul", inputs=["intermediate", "w_up"], outputs=["scaled_output"]
        )
        mul = helper.make_node("Mul", inputs=["scaled_output", "scale"], outputs=["y"])

        graph = helper.make_graph(
            [matmul1, matmul2, mul],
            "LoRAFragment",
            [x_input],
            [y_output],
            [w_down_tensor, w_up_tensor, scale_tensor],
        )

        model = helper.make_model(graph, producer_name="yenpus")
        model.opset_import[0].version = 13
        return model

    def export_to_onnx(
        self,
        in_features: int,
        out_features: int,
        w_down: np.ndarray,
        w_up: np.ndarray,
        output_path: str,
    ) -> None:
        """Export LoRA fragment to ONNX file.

        Args:
            in_features: Input dimension
            out_features: Output dimension
            w_down: Down-projection weights
            w_up: Up-projection weights
            output_path: Path to save .onnx file
        """
        model = self.build_lora_onnx_fragment(in_features, out_features, w_down, w_up)
        onnx.save(model, output_path)

    def extract_lora_weights(
        self, lora_layer: nn.Module
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract LoRA A and B weights from a peft LoRA layer.

        Args:
            lora_layer: PEFT LoRA layer with .lora_A and .lora_B attributes

        Returns:
            (w_down, w_up) weight matrices
        """
        w_down = lora_layer.lora_A.weight.data.cpu().numpy()
        w_up = lora_layer.lora_B.weight.data.cpu().numpy()
        return w_down, w_up
