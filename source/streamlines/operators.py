import bpy
from ..globals import *
from ..vector_field.lib import *
from .generate_cpu import *
from .generate_gpu import *
from .generate_viewpoint import *

# ~~~~~~~~~~~~~~~~~~~~
#      Constants
# ~~~~~~~~~~~~~~~~~~~~

STEP_SIZE_DEFAULT = 0.05
MAX_STEPS_DEFAULT = 50

# ~~~~~~~~~~~~~~~~~~~~
#       Helpers
# ~~~~~~~~~~~~~~~~~~~~

class StreamlineGenPair:
    obj: bpy.types.Object
    curve: bpy.types.Curve
    def __init__(self, obj: bpy.types.Object, curve: bpy.types.Curve):
        self.obj = obj
        self.curve = curve

def create_streamline_object(context, type_name: str, genpair: StreamlineGenPair, select: bool=True) -> bpy.types.Object:
    # create & parent new object linked with created data
    s_obj = bpy.data.objects.new(f'{genpair.obj.name} {type_name} Streamlines', genpair.curve)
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

def create_streamline_objects(context, type_name: str, genpairs: list[StreamlineGenPair]) -> list[bpy.types.Object]:
    objs = [create_streamline_object(context, type_name, genpair, select=False) for genpair in genpairs]

    # select only these created (& deselect active)
    for selected in context.selected_objects:
        selected.select_set(False)
    for obj in objs:
        obj.select_set(True)
    # context.view_layer.objects.active = None

    return objs

def poll_streamlines_generatable(context: bpy.types.Context, must_create_streamlines: bool=True) -> bool:
    '''Whether streamlines are okay to generate based on the given context'''
    # must be in object mode
    if context.mode != 'OBJECT':
        return False
    # active object must be a valid vector field
    vf = get_obj_vector_field(context.object, context=None)
    if vf is None:
        return False
    if must_create_streamlines and not vf.can_create_streamlines():
        return False
    return True

# ~~~~~~~~~~~~~~~~~~~~
#      Operators
# ~~~~~~~~~~~~~~~~~~~~

class CreateStreamlinesViewpoint(bpy.types.Operator):
    '''Create a static, grid seeded streamline visualization of active vector field (CPU)'''
    bl_idname = 'vector_field.streamlines_create_viewpoint'
    bl_label = 'Create View-Based Streamlines'
    bl_options = {'REGISTER', 'UNDO'}

    candidates_seed: bpy.props.IntProperty(
        name='Random Seed',
        description='Seed for candidate streamline generation (0 for random)',
        default=0,
        )
    candidates_seed_count: bpy.props.IntProperty(
        name='Seed Count',
        description='Number of candidate streamlines to seed',
        default=1024,
        min=1,
        )
    step_size: bpy.props.FloatProperty(
        name='Step Size',
        description='Size of simulated steps',
        default=STEP_SIZE_DEFAULT,
        min=0.00001,
        precision=3,
        subtype='DISTANCE',
        )
    max_steps: bpy.props.IntProperty(
        name='Maximum Steps',
        description='Maximum number of steps a streamline can simulate in either direction',
        default=MAX_STEPS_DEFAULT,
        min=1,
        )
    def camera_name_search(self, context, edit_text: str):
        return [o.name_full for o in context.scene.objects if o.type == 'CAMERA']
    camera_obj_name: bpy.props.StringProperty(
        name='Camera',
        description='Camera object whose view projection is used to optimize the streamlines shown',
        search=camera_name_search,
        search_options={'SORT'},
        )
    candidates_chosen: bpy.props.FloatProperty(
        name='Candidates Chosen',
        description='Proportion of best candidate streamlines to display in final visualization',
        default=0.1,
        min=0.0,
        max=1.0,
        precision=3,
        subtype='FACTOR',
        )
    entropy_framebuffer_res: bpy.props.IntProperty(
        name='Entropy Resolution',
        description='Resolution of the internal entropy framebuffer, high values may cause artifacts',
        default=512,
        min=4,
        max=4098,
        subtype='PIXEL',
        )
    output_entropy_field: bpy.props.BoolProperty(
        name='Also Output Entropy Volume',
        description='Additionally creates a volume for the internally calculated entropy field',
        default=False,
        )
    output_entropy_framebuffers: bpy.props.BoolProperty(
        name='Also Output Entropy Framebuffers',
        description='Additionally outputs image data-blocks for internally calculated MEP framebuffers',
        default=False,
        )
    visual_priority: bpy.props.BoolProperty(
        name='Visual Priority',
        description='Whether candidate priority is weighted by screen real estate',
        default=True,
        )

    @classmethod
    def poll(cls, context) -> bool:
        return poll_streamlines_generatable(context)

    def execute(self, context):
        obj = context.object
        vf = get_obj_vector_field(obj, context)

        # fail if vector field invalid
        if not vf:
            failed = True
            self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                f'Selected object "{obj.name}" is not a vector field (point cloud)')
            return {'CANCELLED'}
        if not vf.can_create_streamlines():
            failed = True
            self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                f'Selected vector field "{vf.obj.name}" cannot be visualized with streamlines')
            return {'CANCELLED'}

        # fetch the specified camera
        try:
            camera_obj = bpy.data.objects[self.camera_obj_name]
        except Exception:
            self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                f'Camera object "{self.camera_obj_name}" doesn\'t exist')
            return {'CANCELLED'}

        # make the corresponding streamlines
        try:
            s_curve = generate_viewpoint(
                context=context,
                camera=camera_obj,
                vf=vf,
                candidates_seed=self.candidates_seed,
                candidates_seed_count=self.candidates_seed_count,
                step_size=self.step_size,
                iter_limit=self.max_steps,
                entropy_framebuffer_res=self.entropy_framebuffer_res,
                candidates_chosen=self.candidates_chosen,
                output_entropy_field=self.output_entropy_field,
                output_entropy_framebuffers=self.output_entropy_framebuffers,
                # visual_factor is a float, but we only give a binary choice
                # since it's very much not linear and the visual weight is
                # (I think) impossible to normalize in one pass
                visual_factor=1 if self.visual_priority else 0,
                name=obj.name)
        except OperatorError as e:
            self.report({'ERROR', 'OPERATOR'}, str(e))
            return {'CANCELLED'}
        create_streamline_object(context, 'Viewpoint', StreamlineGenPair(obj, s_curve))

        return {'FINISHED'}

    def invoke(self, context, event):
        # set default camera to the active one, if one exists
        if context.scene is not None and context.scene.camera is not None:
            self.camera_obj_name = context.scene.camera.name_full
        wm = context.window_manager
        return wm.invoke_props_dialog(self)

    def draw(self, context):
        layout = self.layout
        layout.operator_context = 'INVOKE_REGION_WIN'

        layout.label(text='Streamline Generation')
        layout.prop(self, 'candidates_seed')
        layout.prop(self, 'candidates_seed_count')
        layout.prop(self, 'step_size')
        layout.prop(self, 'max_steps')
        layout.separator()
        layout.label(text='Viewpoint Optimization')
        layout.prop(self, 'camera_obj_name')
        layout.prop(self, 'candidates_chosen')
        layout.prop(self, 'entropy_framebuffer_res')
        layout.prop(self, 'visual_priority')
        layout.separator()
        layout.label(text='Extras')
        layout.prop(self, 'output_entropy_field')
        layout.prop(self, 'output_entropy_framebuffers')

class CreateStreamlinesGridGPU(bpy.types.Operator):
    '''Create a static, grid seeded streamline visualization of active vector field (CPU)'''
    bl_idname = 'vector_field.streamlines_create_gpu_grid'
    bl_label = 'Create Grid Streamlines (GPU)'
    bl_options = {'REGISTER', 'UNDO'}

    grid_size: bpy.props.IntVectorProperty(
        name='Grid Size',
        description='Dimensions of seed points grid along each axis',
        default=[8, 8, 8],
        min=1,
        size=3,
        )
    step_size: bpy.props.FloatProperty(
        name='Step Size',
        description='Size of simulated steps',
        default=STEP_SIZE_DEFAULT,
        min=0.00001,
        precision=3,
        subtype='DISTANCE',
        )
    max_steps: bpy.props.IntProperty(
        name='Maximum Steps',
        description='Maximum number of steps a streamline can simulate in either direction',
        default=MAX_STEPS_DEFAULT,
        min=1,
        )

    @classmethod
    def poll(cls, context) -> bool:
        return poll_streamlines_generatable(context)

    def execute(self, context):
        obj = context.object
        vf = get_obj_vector_field(obj, context)

        # fail if vector field invalid
        if not vf:
            failed = True
            self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                f'Selected object "{obj.name}" is not a vector field (point cloud)')
            return {'CANCELLED'}
        if not vf.can_create_streamlines():
            failed = True
            self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                f'Selected vector field "{vf.obj.name}" cannot be visualized with streamlines')
            return {'CANCELLED'}

        # make the corresponding streamlines
        try:
            s_curve = generate_grid_gpu(
                context=context,
                vf=vf,
                grid_size=list(self.grid_size),
                step_size=self.step_size,
                iter_limit=self.max_steps,
                name=obj.name)
        except OperatorError as e:
            self.report({'ERROR', 'OPERATOR'}, str(e))
            return {'CANCELLED'}
        create_streamline_object(context, 'Grid', StreamlineGenPair(obj, s_curve))

        return {'FINISHED'}

    def invoke(self, context, event):
        wm = context.window_manager
        return wm.invoke_props_dialog(self)

    def draw(self, context):
        layout = self.layout
        layout.operator_context = 'INVOKE_REGION_WIN'

        layout.label(text='Seeding')
        layout.prop(self, 'grid_size')
        layout.separator()
        layout.label(text='Streamline Sim')
        layout.prop(self, 'step_size')
        layout.prop(self, 'max_steps')

class CreateStreamlinesRandomGPU(bpy.types.Operator):
    '''Create a static, randomly seeded streamline visualization of active vector field (CPU)'''
    bl_idname = 'vector_field.streamlines_create_gpu_random'
    bl_label = 'Create Random Streamlines (GPU)'
    bl_options = {'REGISTER', 'UNDO'}

    seed: bpy.props.IntProperty(
        name='Random Seed',
        description='Seed for random number generator (0 for random)',
        default=0,
        )
    seed_count: bpy.props.IntProperty(
        name='Seed Count',
        description='Number of streamlines to seed',
        default=512,
        min=1,
        )
    step_size: bpy.props.FloatProperty(
        name='Step Size',
        description='Size of simulated steps',
        default=STEP_SIZE_DEFAULT,
        min=0.00001,
        precision=3,
        subtype='DISTANCE',
        )
    max_steps: bpy.props.IntProperty(
        name='Maximum Steps',
        description='Maximum number of steps a streamline can simulate in either direction',
        default=MAX_STEPS_DEFAULT,
        min=1,
        )

    @classmethod
    def poll(cls, context) -> bool:
        return poll_streamlines_generatable(context)

    def execute(self, context):
        obj = context.object
        vf = get_obj_vector_field(obj, context)

        # fail if vector field invalid
        if not vf:
            failed = True
            self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                f'Selected object "{obj.name}" is not a vector field (point cloud)')
            return {'CANCELLED'}
        if not vf.can_create_streamlines():
            failed = True
            self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                f'Selected vector field "{vf.obj.name}" cannot be visualized with streamlines')
            return {'CANCELLED'}

        # make the corresponding streamlines
        try:
            s_curve = generate_random_gpu(
                context=context,
                vf=vf,
                seed=None if self.seed == 0 else self.seed,
                seed_count=self.seed_count,
                step_size=self.step_size,
                iter_limit=self.max_steps,
                name=obj.name)
        except OperatorError as e:
            self.report({'ERROR', 'OPERATOR'}, str(e))
            return {'CANCELLED'}
        create_streamline_object(context, 'Random', StreamlineGenPair(obj, s_curve))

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

class CreateStreamlinesGridCPU(bpy.types.Operator):
    '''Create a static, grid seeded streamline visualization of active vector field (CPU)'''
    bl_idname = 'vector_field.streamlines_create_cpu_grid'
    bl_label = 'Create Grid Streamlines (CPU)'
    bl_options = {'REGISTER', 'UNDO'}

    grid_size: bpy.props.IntVectorProperty(
        name='Grid Size',
        description='Dimensions of seed points grid along each axis',
        default=[4, 4, 4],
        min=1,
        size=3,
        )
    step_size: bpy.props.FloatProperty(
        name='Step Size',
        description='Size of simulated steps',
        default=STEP_SIZE_DEFAULT,
        min=0.00001,
        precision=3,
        subtype='DISTANCE',
        )
    max_steps: bpy.props.IntProperty(
        name='Maximum Steps',
        description='Maximum number of steps a streamline can simulate in either direction',
        default=MAX_STEPS_DEFAULT,
        min=1,
        )

    @classmethod
    def poll(cls, context) -> bool:
        return poll_streamlines_generatable(context)

    def execute(self, context):
        obj = context.object
        vf = get_obj_vector_field(obj, context)

        # fail if vector field invalid
        if not vf:
            failed = True
            self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                f'Selected object "{obj.name}" is not a vector field (point cloud)')
            return {'CANCELLED'}
        if not vf.can_create_streamlines():
            failed = True
            self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                f'Selected vector field "{vf.obj.name}" cannot be visualized with streamlines')
            return {'CANCELLED'}

        # make the corresponding streamlines
        try:
            s_curve = generate_grid_cpu(
                context=context,
                vf=vf,
                grid_size=list(self.grid_size),
                step_size=self.step_size,
                iter_limit=self.max_steps,
                name=obj.name)
        except OperatorError as e:
            self.report({'ERROR', 'OPERATOR'}, str(e))
            return {'CANCELLED'}
        create_streamline_object(context, 'Grid', StreamlineGenPair(obj, s_curve))

        return {'FINISHED'}

    def invoke(self, context, event):
        wm = context.window_manager
        return wm.invoke_props_dialog(self)

    def draw(self, context):
        layout = self.layout
        layout.operator_context = 'INVOKE_REGION_WIN'

        layout.label(text='Seeding')
        layout.prop(self, 'grid_size')
        layout.separator()
        layout.label(text='Streamline Sim')
        layout.prop(self, 'step_size')
        layout.prop(self, 'max_steps')

class CreateStreamlinesRandomCPU(bpy.types.Operator):
    '''Create a static, randomly seeded streamline visualization of active vector field (CPU)'''
    bl_idname = 'vector_field.streamlines_create_cpu_random'
    bl_label = 'Create Random Streamlines (CPU)'
    bl_options = {'REGISTER', 'UNDO'}

    seed: bpy.props.IntProperty(
        name='Random Seed',
        description='Seed for random number generator (0 for random)',
        default=0,
        )
    seed_count: bpy.props.IntProperty(
        name='Seed Count',
        description='Number of streamlines to seed',
        default=64,
        min=1,
        )
    step_size: bpy.props.FloatProperty(
        name='Step Size',
        description='Size of simulated steps',
        default=STEP_SIZE_DEFAULT,
        min=0.00001,
        precision=3,
        subtype='DISTANCE',
        )
    max_steps: bpy.props.IntProperty(
        name='Maximum Steps',
        description='Maximum number of steps a streamline can simulate in either direction',
        default=MAX_STEPS_DEFAULT,
        min=1,
        )

    @classmethod
    def poll(cls, context) -> bool:
        return poll_streamlines_generatable(context)

    def execute(self, context):
        obj = context.object
        vf = get_obj_vector_field(obj, context)

        # fail if vector field invalid
        if not vf:
            failed = True
            self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                f'Selected object "{obj.name}" is not a vector field (point cloud)')
            return {'CANCELLED'}
        if not vf.can_create_streamlines():
            failed = True
            self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                f'Selected vector field "{vf.obj.name}" cannot be visualized with streamlines')
            return {'CANCELLED'}

        # make the corresponding streamlines
        try:
            s_curve = generate_random_cpu(
                context=context,
                vf=vf,
                seed=None if self.seed == 0 else self.seed,
                seed_count=self.seed_count,
                step_size=self.step_size,
                iter_limit=self.max_steps,
                name=obj.name)
        except OperatorError as e:
            self.report({'ERROR', 'OPERATOR'}, str(e))
            return {'CANCELLED'}
        create_streamline_object(context, 'Random', StreamlineGenPair(obj, s_curve))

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
#        Panels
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
        return poll_streamlines_generatable(context, False)

    def draw(self, context):
        layout = self.layout
        obj = context.active_object

        c_header, c_body = layout.panel(self.bl_idname + '_creation')
        c_header.label(text='Creation')
        if c_body is not None:
            c_ops = c_body.column(align=True)
            c_ops.operator(CreateStreamlinesViewpoint.bl_idname, text='View-Based')
            c_ops.operator(CreateStreamlinesRandomGPU.bl_idname, text='Random (GPU)')
            c_ops.operator(CreateStreamlinesGridGPU.bl_idname, text='Grid (GPU)')
            c_ops.operator(CreateStreamlinesRandomCPU.bl_idname, text='Random (CPU)')
            c_ops.operator(CreateStreamlinesGridCPU.bl_idname, text='Grid (CPU)')

        ########################################################################
        # todo: get child streamline visualizations and allow regenerating them, etc.
        ########################################################################
        # layout.separator()
        # m_header, m_body = layout.panel(self.bl_idname + '_manage')
        # m_header.label(text='Manage Existing')
        # if m_body is not None:
        #     m_list = m_body.column(align=True)
        #     m_body.label(text='(to be implemented!)')

# ~~~~~~~~~~~~~~~~~~~~
#     Registration
# ~~~~~~~~~~~~~~~~~~~~

classes = [
    CreateStreamlinesViewpoint,
    CreateStreamlinesGridGPU,
    CreateStreamlinesRandomGPU,
    CreateStreamlinesGridCPU,
    CreateStreamlinesRandomCPU,
    VIEW3D_PT_streamline_management,
]

def register_operators():
    for c in classes:
        bpy.utils.register_class(c)

def unregister_operators():
    for c in classes:
        bpy.utils.unregister_class(c)