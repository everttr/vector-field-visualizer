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
    s_obj = bpy.data.objects.new(f'{genpair.obj.name} Streamlines', genpair.curve)
    for collection in genpair.obj.users_collection:
        collection.objects.link(s_obj)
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
    # context.view_layer.objects.active = None

    return objs

# ~~~~~~~~~~~~~~~~~~~~
#      Operations
# ~~~~~~~~~~~~~~~~~~~~

class CreateStaticStreamlines(bpy.types.Operator):
    '''Create a static streamline visualization of selected vector field (CPU)'''
    bl_idname = 'vector_field.streamlines_create_basic_static'
    bl_label = 'Create Streamlines (Static)'
    bl_options = {'REGISTER', 'UNDO'}

    seed: bpy.props.IntProperty(
        name='Random Seed',
        description='Seed for random number generator (0 for random)',
        default=0,
        )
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
    max_steps: bpy.props.IntProperty(
        name='Maximum Steps',
        description='Maximum number of steps a streamline can simulate in either direction',
        default=200,
        min=1,
        )

    @classmethod
    def poll(cls, context) -> bool:
        # must be in object mode
        if context.mode != 'OBJECT':
            return False
        # must have nonempty selection
        if len(context.selected_objects) == 0:
            return False
        # active object must be a valid vector field
        vf = get_obj_vector_field(context.view_layer.objects.active)
        if vf is None:
            return False
        if not vf.can_create_streamlines():
            return False
        return True

    def execute(self, context):
        obj = context.active_object
        vf = get_obj_vector_field(obj)

        # fail if vector field invalid
        if not vf:
            failed = True
            self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                f'Selected object "{obj.name}" is not a vector field (point cloud)')
            return {'CANCELLED'}
        if not vf.can_create_streamlines():
            failed = True
            self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                f'Selected vector field "{vf.pc.name}" cannot be visualized with streamlines')
            return {'CANCELLED'}

        # make the corresponding streamlines
        s_curve = generate_static(
            vf,
            seed_count=self.seed_count,
            step_size=self.step_size,
            seed=None if self.seed == 0 else self.seed,
            iter_limit=self.max_steps,
            name=obj.name)
        create_streamline_object(context, StreamlineGenPair(obj, s_curve))

        return {'FINISHED'}

    def invoke(self, context, event):
        wm = context.window_manager
        return wm.invoke_props_dialog(self)

    def draw(self, context):
        layout = self.layout
        layout.operator_context = 'INVOKE_REGION_WIN'

        layout.label(text='Seeding')
        layout.prop(self, 'seed')
        layout.prop(self, 'seed_count')
        layout.separator()
        layout.label(text='Streamline Sim')
        layout.prop(self, 'step_size')
        layout.prop(self, 'max_steps')

# ~~~~~~~~~~~~~~~~~~~~
#        Menus
# ~~~~~~~~~~~~~~~~~~~~

class VIEW3D_PT_streamline_management(bpy.types.Panel):
    '''Allows management of the streamline visualizations of vector fields'''
    bl_idname = 'VIEW3D_PT_streamline_management'
    bl_label = 'Streamline Management'
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'data'
    bl_icon = 'FORCE_TURBULENCE' # or: FORCE_FORCE, INDIRECT_ONLY_OFF, UV_SYNC_SELECT

    @classmethod
    def poll(cls, context) -> bool:
        obj = context.active_object
        if not obj:
            return False
        if not get_obj_vector_field(obj):
            return False
        return True

    def draw(self, context):
        layout = self.layout
        obj = context.active_object

        c_header, c_body = layout.panel(self.bl_idname + '_creation')
        c_header.label(text='Creation')
        c_ops = c_body.column(align=True)
        c_ops.operator(CreateStaticStreamlines.bl_idname, text='Basic (Static, CPU)')

        layout.separator()
        e_header, e_body = layout.panel(self.bl_idname + '_manage')
        e_header.label(text='Manage Existing')
        e_list = e_body.column(align=True)
        e_body.label(text='(to be implemented!)')
        # todo: get child streamline visualizations and allow regenerating them, etc.

# ~~~~~~~~~~~~~~~~~~~~
#     Registration
# ~~~~~~~~~~~~~~~~~~~~

classes = [
    CreateStaticStreamlines,
    VIEW3D_PT_streamline_management,
]

def register_operators():
    for c in classes:
        bpy.utils.register_class(c)

def unregister_operators():
    for c in classes:
        bpy.utils.unregister_class(c)