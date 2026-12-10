# SPDX-License-Identifier: MPL-2.0 AND LicenseRef-Commons-Clause-License-Condition-1.0
# <!-- // /*  d a r k s h a p e s */ -->

# 從依賴關係中解析nn.module的實驗例程 experimental routines to parse nn.module out of dependencies
import os
import importlib
from importlib.util import find_spec
from inspect import isclass
from types import ModuleType
from typing import List, Tuple, Type, Callable

from importlib import import_module
from inspect import getmro
from types import ModuleType
from typing import Callable

tag = lambda path: path.rsplit(".", 1)  # noqa
run = lambda parts: getattr(import_module(parts[0]), parts[1])


def write_json_file(folder_path_named: str, file_name: str, data: Any, mode: str = "tw") -> None:
    """Save a file to disk as UTF8 JSON\n
    :param folder_path_named: The location to save
    :param file_name: A file name to save with
    :param data: The content to save
    :param mode: Type of open to use (default truncate-write)
    :returns: Dictionary of json data
    """
    import json
    import os

    if ".json" not in file_name:
        file_name += ".json"
    document = os.path.join(folder_path_named, os.path.basename(file_name))
    if os.path.exists(document):
        try:
            os.remove(document)
        except FileNotFoundError as error_log:
            print(f"'File was detected but not found to remove: {document}.'{error_log}")

    with open(document, mode, encoding="UTF-8") as i:
        json.dump(data, i, ensure_ascii=False, indent=4, sort_keys=False)


def read_json_file(file_path_absolute: str, mode="tr") -> dict:
    """Open json file as UTF8 JSON
    :param file_path_absolute: Location of the file
    :param mode: Type of read to use
    :returns: Dictionary of json data
    """
    import json

    with open(file_path_absolute, mode, encoding="UTF-8") as f:
        return json.load(f)


def get_attribute_chain(root_object: Callable | ModuleType, attribute_path: str) -> Callable | ModuleType:
    """Retrieve a nested attribute from *root_object* using a dot-separated string.\n
    :param root_object : The object from which the attribute chain will be resolved.
    :param attribute_path : Dot-separated attribute names, e.g. ``"ops.cnn.yolos"``.
    :returns: The final attribute value reached by following the chain.
    :raises: AttributeError If any part of the chain does not exist on the current object."""
    current = root_object
    for part in attribute_path.split("."):
        current = getattr(current, part)
    return current


def get_import_chain(class_path: str) -> Callable | ModuleType:
    """Retrieve a class object from dot-separated string reference.\n
    :param class_path : The object from which the attribute chain will be resolved.
    :returns: The final imported object reached by following the chain.
    :raises: AttributeError If any part of the chain does not exist on the current object."""
    library_name = class_path.split(".")[0]
    attribute_path = class_path.replace(library_name + ".", "")
    library = import_module(library_name)
    path_chain = get_attribute_chain(library, attribute_path)
    return path_chain


async def find_classes_in_library(library_name: ModuleType, parent_class: Type) -> List[Tuple[str, Type]]:
    visited = set()
    found = []
    exclude_list = [
        "llvmlite.binding.ffiwatermarking",
        "transformers.utils.sentencepiece_model_pb2",
        "transformers.kernels.falcon_mamba",
        "selective_scan_with_ln_interface",
        "transformers.utils.notebook",
        "transformers.modeling_flax_utils",
        "transformers.modeling_flax_pytorch_utils",
        "transformers.models.albert.modeling_flax_albert",
        "transformers.models.biogpt.modular_biogpt",
        "transformers.models.wavlm.modular_wavlm",
        "transformers.models.gemma3.modular_gemma3",
        "transformers.models.data2vec.modular_data2vec_audio",
        "transformers.models.gemma3n.modular_gemma3n",
        "transformers.models.pop2piano.tokenization_pop2piano",
        "transformers.models.dinov2_with_registers.modular_dinov2_with_registers",
        "transformers.models.kyutai_speech_to_text.modular_kyutai_speech_to_text",
        "transformers.models.perception_lm.modular_perception_lm",
        "transformers.models.llava_next_video.modular_llava_next_video",
        "transformers.models.pe_audio_video.convert_pe_audio_video_to_hf",
        "transformers.models.pop2piano.convert_pop2piano_weights_to_hf",
        "transformers.cli.transformers",
        "transformers.cli.serve",
        "transformers.tokenization_mistral_common",
        "transformers.integrations",
        "transformers.keras_callbacks",
        "transformers.tf_utils",
        "transformers.generation.tf_logits_process",
        "transformers.generation.tf_utils",
        "diffusers.utils.import_utils",
        "diffusers.pipelines.consisid.consisid_utils",
        "diffusers.pipelines.stable_diffusion_safe",
        "diffusers.pipelines.skyreels_v2",  # demands ftfy dep
        "diffusers.pipelines.stable_diffusion.pipeline_onnx_stable_diffusion_inpaint_legacy",
        "diffusers.pipelines.stable_diffusion_k_diffusion",  # demands kdiffusion
        "diffusers.pipelines.deprecated",
        "diffusers.schedulers.scheduling_cosine_dpmsolver_multistep",  # needs torchsde
        "diffusers.schedulers.scheduling_dpmsolver_sde",
        "mlx_lm.models.olmo",  # demands al-olmo"
        "mlx_lm.test",
        "mlx_lm.evaluate",
        "mlx_audio.server",
        "mlx_audio.sts.voice_pipeline",
        "mlx_audio.stt.models.whisper.timing",
        "mlx_audio.stt.models.whisper.__init__",
        "mlx_audio.stt.models.whisper.whisper",
        "numba",
        "numba.core.configtorch.backends",  # demands coreml, onnx_script, etc
        "torch.utils.tensorboard",  # demands tensorboard
        "torch.testing",
    ]
    class_exclusions = [
        "pipeline_stable_diffusion_k_diffusion",
        "pipeline_onnx_stable_diffusion_inpaint",
        "CogView4PlusPipelineOutput",
        "OnnxStableDiffusionInpaintPipelineLegacy",
        "CogView3PlusPipelineOutput",
    ]

    async def recurse(module_name: str):
        if module_name in visited:
            return
        visited.add(module_name)
        spec = find_spec(module_name)
        if not spec or not spec.origin:
            return
        if module_name not in exclude_list and "_tf" not in module_name and not any([segment.startswith("_") for segment in module_name.split(".")]):
            try:
                module = importlib.import_module(module_name)
            except (ModuleNotFoundError, ImportError):
                return
            for name in dir(module):
                if name not in class_exclusions and not list([exclusion for exclusion in class_exclusions if exclusion in name]):
                    obj = getattr(module, name)
                    if isclass(obj) and issubclass(obj, parent_class):
                        found.append((str(obj).replace("class ", ""), name))
            if spec.submodule_search_locations:
                path = spec.submodule_search_locations[0]
                for entry in os.listdir(path):
                    if entry.startswith("__") or entry in {"tests", "assets"}:
                        continue
                    full_path = os.path.join(path, entry)
                    if os.path.isdir(full_path):
                        await recurse(f"{module_name}.{entry}")
                    elif entry.endswith(".py"):
                        mod_name = entry[:-3]
                        if mod_name != "watermarking" and mod_name != "_VF":
                            await recurse(f"{module_name}.{mod_name}")

    await recurse(library_name.__name__)
    return found


async def find_modules(keyword: str, library_name: str, base_class: str) -> None:
    from importlib import import_module

    results = []

    library = import_module(library_name)
    parent_class = get_import_chain(base_class)
    subclasses: tuple[Callable, str] = await find_classes_in_library(library, parent_class)
    for subclass_name in subclasses:
        name = subclass_name[1]
        if keyword in name and "For" not in name:
            results.append(name)
    print(results)


async def find_nn():
    from importlib import import_module

    package_args = {
        "mlx_audio": "mlx.nn",
        "mlx_lm": "mlx.nn",
        "mflux": "mlx.nn",
        "transformers": "torch.nn",
        "diffusers": "torch.nn",
    }
    results = []
    for pkg, module in package_args.items():
        pkg_obj = import_module(pkg)
        module_obj = import_module(module).Module
        results.extend(await find_classes_in_library(pkg_obj, module_obj))
    data = {cls: name for cls, name in results}
    write_json_file(".", "nn_modules.json", data)
    print(f"Wrote {len(results)} lines.")


async def order_nn_modules():
    from collections import defaultdict
    import re

    key_sort = defaultdict(set)
    nn_sources: dict[str, str] = read_json_file("nn_sources.json")
    pkg_modules: dict[str, str] = read_json_file("nn_modules.json")
    for module, name in pkg_modules.items():
        model_name = None
        pattern = r"(\b(models.|mflux\.community.|pipelines.|generation.candidate_generator.|time_series_utils.|distributed.fsdp.|activations.|quantizers.base|transformers.loss.|transformers.integrations.|mlx_lm.dwq|nn.modules.loss)\b)"
        match = re.search(pattern, module)
        if match:
            match_segment = match.group()
            model_name = module.split(match_segment)[1].partition(".")[0]
            for nn_type in nn_sources.keys():
                if nn_type.lower() in name.lower():
                    key_sort[model_name].add(nn_type.lower())
        else:
            print(module)
    key_set = key_sort.copy()
    for i in key_set:
        key_sort[i] = list(key_set[i])
    write_json_file(".", "nn_order.json", key_sort)
    print(f"Wrote {len(key_sort)} lines.")


def main():
    import argparse
    import asyncio

    default_library = "transformers"
    default_base = "torch.nn.Module"

    parser = argparse.ArgumentParser(description="Scan library for child modules")
    parser.add_argument("keyword", default="torch.nn.Module", type=str, help="A keyword to match. Search will be case sensitive.")

    parser.add_argument(
        "-l",
        "--library_name",
        default=default_library,
        type=str,
        required=False,
        help=f"Name of the library to scan (default: {default_library})",
    )
    parser.add_argument(
        "-p",
        "--parent_class",
        default=default_base,
        type=str,
        required=False,
        help=f"Parent nn class to filter by eg: 'torch.nn.Module','mlx.nn.Module', etc. (default {default_base})",
    )

    args = parser.parse_args()
    keyword = args.keyword
    library_name = args.library_name
    parent_class = args.parent_class
    asyncio.run(find_modules(keyword, library_name, parent_class))


if __name__ == "__main__":
    main()
