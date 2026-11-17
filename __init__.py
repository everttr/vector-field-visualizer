bl_info = {
    'name': 'Vector Field Visualizer',
    'author': 'Reed Evertt',
    'blender': (5, 2, 2),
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
    print('')
    print('')
    print('----- hello from vector field visualizer!')
    from .source import register as register_source
    register_source()

def unregister():
    from .source import unregister as unregister_source
    register_source()
