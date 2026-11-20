import bpy
from ..globals import *
from ..vector_field.lib import *
from .generate_static import generate as generate_static

# ~~~~~~~~~~~~~~~~~~~~
#        Helpers
# ~~~~~~~~~~~~~~~~~~~~

class StreamlineGenPair:
    obj: bpy.types.Object
    curve: bpy.types.Curve
    def __init__(self, obj: bpy.types.Object, curve: bpy.types.Curve):
        self.obj = obj
        self.curve = curve

def create_streamline_object(context, genpair: StreamlineGenPair, select: bool=True) -> bpy.types.Object:
    # create & parent new object linked with created data
    s_obj = bpy.data.objects.new(f'{genpair.obj.name} Streamline Viz', genpair.curve)
    s_obj.parent = genpair.obj # this copies the transform!

    # select & set active only this one
    if select:
        for selected in context.selected_objects:
            selected.select_set(False)
        s_obj.select_set(True)
        context.view_layer.objects.active = s_obj
    return s_obj

def create_streamline_objects(context, genpairs: list[StreamlineGenPair]) -> list[bpy.types.Object]:
    objs = [create_streamline_object(context, genpair, select=False) for genpair in genpairs]

    # select only these created (& deselect active)
    for selected in context.selected_objects:
        selected.select_set(False)
    for obj in objs:
        obj.select_set(True)
    context.view_layer.objects.active = None

    return objs

# ~~~~~~~~~~~~~~~~~~~~
#      Operations
# ~~~~~~~~~~~~~~~~~~~~

class CreateStaticStreamlines(bpy.types.Operator):
    '''Create a static streamline visualization of selected vector field (CPU)'''
    bl_idname = 'vector_field.streamlines_create_basic_static'
    bl_label = 'Create Streamlines (Static)'
    bl_options = {'REGISTER', 'UNDO'}

    seed_count: bpy.props.IntProperty(
        name='Seed Count',
        description='Number of streamlines to seed',
        default=40,
        min=1,
        )
    step_size: bpy.props.FloatProperty(
        name='Step Size',
        description='Size of simulated steps',
        default=0.05,
        min=0.00001,
        precision=3,
        )

    @classmethod
    def poll(cls, context):
        # must be in object mode
        if context.mode != 'OBJECT':
            return False
        # must have nonempty selection
        if len(context.selected_objects) == 0:
            return False
        # all selected objects must be vector fields
        for obj in context.selected_objects:
            if not get_obj_vector_field(obj):
                return False
        return True

    def execute(self, context):
        vfs = list[VectorFieldHandler]

        # get all valid vector fields from selected objects
        for obj in context.selected_objects:
            vf = get_obj_vector_field(obj)
            if not vf:
                failed = True
                self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                    f'Selected object "{obj.name}" is not a vector field (point cloud)')
                return {'CANCELLED'}
            vfs.append(vf)

        # make the corresponding streamlines out of them
        s_curves = []
        for obj, vf in zip(context.selected_objects, vfs):
            s_curves.append(StreamlineGenPair(
                obj,
                generate_static(vf, seed_count=self.seed_count, step_size=self.step_size, name=obj.name)
            ))
        create_streamline_objects(context, s_curves)

        return {'FINISHED'}

# ~~~~~~~~~~~~~~~~~~~~
#        Menus
# ~~~~~~~~~~~~~~~~~~~~

class VIEW3D_PT_create_streamlines(bpy.types.Panel):
    bl_idname = 'VIEW3D_PT_create_streamlines'
    bl_label = 'Streamline Creation'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_context = 'object'

    def draw(self, context):
        layout = self.layout
        layout.operator_context = 'INVOKE_REGION_WIN'
        layout.operator(CreateStaticStreamlines.bl_idname, text='Basic (Static, CPU)')

def sidebar_menu_func(self, context):
    layout = self.layout
    layout.operator_context = 'INVOKE_REGION_WIN'
    layout.label(text='Streamline Visualization Tools')
    layout.separator()
    layout.panel('VIEW3D_PT_create_streamlines')
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # todo: fix this! Layout panels can not be used in this context!
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# ~~~~~~~~~~~~~~~~~~~~
#     Registration
# ~~~~~~~~~~~~~~~~~~~~

classes = [
    CreateStaticStreamlines,
    VIEW3D_PT_create_streamlines,
]

def register_operators():
    for c in classes:
        bpy.utils.register_class(c)

    bpy.types.VIEW3D_MT_editor_menus.append(sidebar_menu_func)

def unregister_operators():
    from bpy.utils import unregister_class
    for c in classes:
        bpy.utils.unregister_class(c)

    bpy.types.VIEW3D_MT_editor_menus.remove(sidebar_menu_func)