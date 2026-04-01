import mtk_converter
converter = mtk_converter.PyTorchConverter.from_script_module_file(
    'yolov8s.torchscript', input_shapes=[(1, 3, 640, 640)]
)
converter.convert_to_tflite('yolov8s_mtk_n6_fp32.tflite',tflite_op_export_spec='builtin_first')