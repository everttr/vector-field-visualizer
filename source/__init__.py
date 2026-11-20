
def register():
    from .object import register as register_object
    register_object()
    from .streamlines import register as register_streamlines
    register_streamlines()
    from .vector_field import register as register_vector_field
    register_vector_field()

def unregister():
    from .object import unregister as unregister_object
    unregister_object()
    from .streamlines import unregister as unregister_streamlines
    unregister_streamlines()
    from .vector_field import unregister as unregister_vector_field
    unregister_vector_field()
