import os

import folder_paths

FOLDERS = ("minimax_h3_looped", "loras", "diffusion_models")
folder_paths.add_model_folder_path(FOLDERS[0], os.path.join(folder_paths.models_dir, FOLDERS[0]))


def choices(preferred):
    found = [f"{folder}/{name.replace(os.sep, '/')}" for folder in FOLDERS
             for name in folder_paths.get_filename_list(folder) if name.lower().endswith(".safetensors")]
    return sorted(found, key=lambda x: (not x.endswith(preferred), not x.startswith(FOLDERS[0]+"/"), x))


def resolve(choice):
    folder, _, path = choice.partition("/")
    if folder not in FOLDERS or not path.lower().endswith(".safetensors"):
        raise ValueError("Choose a safetensors file in one of the registered model folders")
    return folder_paths.get_full_path_or_raise(folder, path)


from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
