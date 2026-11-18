from ..source.globals import *
import bpy
from pathlib import Path

RESOURCE_LIST = [
    ('geometry_nodes.blend', [
        ('Node Groups', 'node_groups', [
            'Vector Grid on Points'
        ])
    ]),
]

def file_loaded(file):
    if file_loaded.performed:
        return

    link_resources()

    # don't link in the same session
    file_loaded.performed = True
file_loaded.performed = False

def link_resources():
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
        for inner_path, internal_path, objects in resource_pairs:
            for object_name in objects:
                # abort if resource is already loaded
                # (we just have to go off of path/name. unfortunate but what can you do)
                if bpy.data.path_resolve(internal_path).get(object_name):
                    continue

                # if all checks passed, load from library object by object
                bpy.ops.wm.append(
                    filepath=str(library_path / inner_path / object_name),
                    directory=str(library_path / inner_path),
                    filename=object_name,
                    check_existing=True,
                    set_fake=True,
                    link=True,
                    autoselect=False,
                )

def register():
    # we can't operate on blender data during startup,
    # so only do so if we can get access said data
    try:
        _ = bpy.data.objects
        link_resources()
    except AttributeError:
        ...
    bpy.app.handlers.load_post.append(file_loaded)

def unregister():
    # actually not sure how to unlink a library loaded like this
    ...
