from ..source.globals import *
import bpy
from bpy.app.handlers import persistent
from pathlib import Path

RESOURCE_LIST = [
    ('vector_field_geometry_nodes.blend', [
        ('NodeTree', 'node_groups', VFV_NODE_GROUPS, [
            VFV_NG_GRID_VISUALIZER,
            VFV_NG_MOD_UNIFORM,
            VFV_NG_MOD_NOISE,
            VFV_NG_ENTROPY_VOLUME,
        ]),
    ]),
]

@persistent
def file_loaded(file):
    # (there used to be more logic here...)
    link_resources()

def link_resources():
    clear_resource_links()

    # get reference to addon dir
    addon_path = Path(get_this_addon().__file__).parent

    # get reference to project dir
    try:
        this_blend_file = Path(bpy.data.filepath)
    except AttributeError:
        # sometimes happens if launches on default file
        this_blend_file = None

    for lib, resource_pairs in RESOURCE_LIST:
        library_path = addon_path / 'library' / lib
        # abort if this would cause recursive linking
        if library_path == this_blend_file:
            continue

        # load all relevant resources in the library .blend
        for inner_path, api_path, our_dict, objects in resource_pairs:
            for object_name in objects:
                api_data = bpy.data.path_resolve(api_path)
                obj_key = (object_name, str(library_path))
                # abort if resource is already loaded
                if obj_key in api_data:
                    our_dict[object_name] = api_data[obj_key]
                    continue

                # if all checks passed, load from library object by object
                bpy.ops.wm.link(
                    # filepath=str(library_path / inner_path / object_name), # not strictly required
                    directory=str(library_path / inner_path),
                    filename=object_name,
                    link=True,
                    autoselect=False,
                )

                # then add it to our own dictionary so we can reference the right one!
                our_dict[object_name] = api_data[obj_key]

def register():
    # libraries are linked per-open file,
    # so we have to re-link on every new one
    # (this also saves us from modifying bpy.data during startup, which isn't allowed)
    bpy.app.handlers.load_post.append(file_loaded)

def unregister():
    # remove handlers
    bpy.app.handlers.load_post.remove(file_loaded)

    # unlink all data from addon's libraries
    libs = []
    for lib_name, _ in RESOURCE_LIST:
        if lib_name in bpy.data.libraries:
            libs.append(bpy.data.libraries[lib_name])
    if len(libs) > 0:
        bpy.data.batch_remove(ids=tuple(libs))
