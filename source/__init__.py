
def register():
    from .object import register as register_object
    register_object()

def unregister():
    from .object import unregister as unregister_object
    unregister_object()
