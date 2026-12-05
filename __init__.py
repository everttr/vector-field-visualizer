bl_info = {
    'name': 'Vector Field Visualizer',
    'author': 'Reed Evertt',
    'blender': (5, 3, 0), # SSBO support (used heavily in my compute shader code) added in 5.3
    'version': (0, 0, 1),
    'description': 'Manipulate & visualize vector field data, inc. streamlines',
    'location': 'tbd!',
    'warning': '',
    'doc_url': '',
    'tracker_url': '',
    'category': 'Object',
}

import bpy

def register():
    from .source import register as register_source
    register_source()
    from .library import register as register_library
    register_library()

def unregister():
    from .source import unregister as unregister_source
    unregister_source()
    from .library import unregister as unregister_library
    unregister_library()
