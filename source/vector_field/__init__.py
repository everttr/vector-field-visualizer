
def register():
    from .lib import register as register_lib
    register_lib()

def unregister():
    from .lib import unregister as unregister_lib
    unregister_lib()
