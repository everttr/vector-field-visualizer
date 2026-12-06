import bpy
import numpy as np
import mathutils
from enum import StrEnum
from ..globals import *

# ~~~~~~~~~~~~~~~~~~~~
#       Helpers
# ~~~~~~~~~~~~~~~~~~~~

def create_vector_field_object(
    context,
    pc: bpy.types.PointCloud,
    size: tuple[int],
    dims: tuple[float],
    grid_visualizer: bool=True
) -> bpy.types.Object:
    # Set custom properties as required
    vfhandler_from_pc_new(pc, size, dims)

    # create & place new object linked with created data
    obj = bpy.data.objects.new('Vector Field', pc)
    context.scene.collection.objects.link(obj)

    if grid_visualizer:
        # add basic grid visualizer for object
        m = obj.modifiers.new('Arrow Grid Visualizer', 'NODES')
        m.node_group = VFV_NODE_GROUPS[VFV_NG_GRID_VISUALIZER]
        # set default sizes & such
        point_spacing = np.divide(dims, size)
        min_spacing = np.min(point_spacing[np.nonzero(point_spacing)])
        m.properties.inputs[VFV_NG_SOCKET_ARROW_SCALE]['value'] = min_spacing * VFV_ARROW_SCALE_PER_UNIT
        m.properties.inputs[VFV_NG_SOCKET_ARROW_WIDTH]['value'] = min_spacing * VFV_ARROW_WIDTH_PER_UNIT

    # select & set active only created
    for selected in context.selected_objects:
        selected.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj

    return obj

def set_vector_field_attributes(
    pc: bpy.types.PointCloud,
    data: np.ndarray,
    size: tuple[int],
    world_size: tuple[float]
) -> None:
    # point coordinate grid
    # this horrible expression below just creates a 3D grid... why's there no simple function?
    coords = np.array(
        np.meshgrid(
            np.linspace(0, world_size[0], size[0], dtype=np.float32),
            np.linspace(0, world_size[1], size[1], dtype=np.float32),
            np.linspace(0, world_size[2], size[2], dtype=np.float32),
            indexing='ij'
        )
    ).T.reshape((-1, 3))
    linear_coords = coords.reshape((-1))
    pc.points.foreach_set('co', linear_coords)
    # apply a smaller radius just so density is visible at a normal scale
    point_spacing = np.divide(world_size, size)
    radius = np.min(point_spacing[np.nonzero(point_spacing)]) * VFV_POINT_RADIUS_PER_UNIT
    radii = np.full_like(linear_coords, radius, dtype=np.float32)
    pc.points.foreach_set('radius', radii)
    # the vector data itself
    linear_data = data.reshape((-1))
    pc.attributes[VFV_ATTR_VEC].data.foreach_set('vector', linear_data)

# ~~~~~~~~~~~~~~~~~~~~
#      Operations
# ~~~~~~~~~~~~~~~~~~~~

class AddVectorFieldFromFileOperator(bpy.types.Operator):
    '''Add a vector field object with data loaded from disc'''
    bl_idname = 'vector_field.vector_field_from_file_add'
    bl_label = 'Add Vector Field (From File)'
    bl_options = {'REGISTER', 'UNDO'}

    file_path: bpy.props.StringProperty(
        name='File Path',
        description='Path to vector field data file',
        subtype='FILE_PATH',
        )
    vec_scale: bpy.props.FloatVectorProperty(
        name='Vector Scale',
        description='Element-wise multiplier for imported vector data (Z unused if 2D)',
        default=[1.0, 1.0, 1.0],
        precision=2,
        size=3,
        )
    world_size: bpy.props.FloatVectorProperty(
        name='World Size',
        description='Dimensions of the created vector field in the scene world (Z unused if 2D)',
        default=[5.0, 5.0, 5.0],
        min=0.00001,
        precision=2,
        size=3,
        )

    @classmethod
    def poll(cls, context):
        return context.scene is not None

    def execute(self, context):
        try:
            f = open(self.file_path, 'rt')
        except:
            self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                f'Input file "{self.file_path}" cannot be opened')
            return {'CANCELLED'}

        data = None
        size = None
        totalsize = None
        dim = None

        with f:
            if self.file_path.endswith('.csv'):
                # parse initial dimensions line
                dimLine = f.readline()
                if not dimLine:
                    self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                        f'Input file is empty')
                    return {'CANCELLED'}
                try:
                    size = tuple([int(n.strip()) for n in dimLine.split(',', 3)])
                except ValueError:
                    self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                        'Input file\'s first line should start be dimension specifications,'
                        f'instead got "{f'{dimLine[:30]}...' if len(dimLine) > 30 else dimLine}"')
                    return {'CANCELLED'}
                if len(size) < 2 or len(size) > 3:
                    self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                        'Input file should specify either 2 or 3 dimensions,'
                        f'instead got {len(size)}')
                    return {'CANCELLED'}
                dim = len(size)
                totalsize = np.prod(size)

                # parse all the individual vectors
                data = np.zeros((totalsize, dim), dtype=np.float32)
                for i in range(totalsize):
                    line = f.readline()
                    if not line:
                        self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                            f'Input file\'s ended early. Expected {totalsize} vectors')
                        return {'CANCELLED'}
                    try:
                        data[i] = np.array([float(n.strip()) for n in line.split(',', dim)])
                    except ValueError:
                        self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                            f'Input file contains unparseable line: "{line}"')
                        return {'CANCELLED'}

                # check for extra unparsed data
                line = f.readline()
                if line and len(line.strip()) > 0:
                    # don't crash, just warn
                    self.report({'WARN', 'OPERATOR'},
                        f'There is more data in the input file than expected. It has been dropped')
            else:
                # no other file types currently supported
                self.report({'ERROR', 'ERROR_INVALID_INPUT'},
                    f'File type "{self.file_path[self.file_path.rfind('.'):]}" unsupported')
                return {'CANCELLED'}

        # scale data
        vec_scale = list(self.vec_scale)
        data *= vec_scale[:len(size)]

        # if 2D, convert to 3D
        world_size = list(self.world_size)
        if len(size) == 2:
            size = size + (1,)
            data = np.hstack((data, np.zeros((totalsize, 1), dtype=np.float32)))
            world_size[2] = 0

        # create vector field (point cloud)
        pc = bpy.data.pointclouds.new("Vector Field Data")
        pc.attributes.new(VFV_ATTR_VEC, type='FLOAT_VECTOR', domain='POINT')
        pc.resize(totalsize)
        set_vector_field_attributes(pc, data, size, world_size)

        # create scene object
        create_vector_field_object(context, pc, size=size, dims=tuple(world_size))

        # leave with a bow
        self.report({'INFO', 'OPERATOR'},
            f'Vector field data successfully imported')
        return {'FINISHED'}

    def invoke(self, context, event):
        wm = context.window_manager
        return wm.invoke_props_dialog(self)

    def draw(self, context):
        layout = self.layout
        layout.operator_context = 'INVOKE_REGION_WIN'

        layout.label(text='Import Properties')
        layout.prop(self, 'file_path')
        layout.prop(self, 'vec_scale')
        layout.separator()
        layout.label(text='Object Properties')
        layout.prop(self, 'world_size')

class AddVectorFieldGenerateOperator(bpy.types.Operator):
    '''Add a new vector field object with generated/sampled values'''
    bl_idname = 'vector_field.vector_field_generate_add'
    bl_label = 'Add Vector Field (Generated)'
    bl_options = {'REGISTER', 'UNDO'}

    dim_count: bpy.props.IntProperty(
        name='Dimension Count',
        description='Number of dimensions in the vector field',
        default=3,
        min=2,
        max=3,
        )
    dim1: bpy.props.IntProperty(
        name='X Size',
        description='Size of the vector field in the X dimension',
        default=10,
        min=1,
        soft_max=500,
        )
    dim2: bpy.props.IntProperty(
        name='Y Size',
        description='Size of the vector field in the Y dimension',
        default=10,
        min=1,
        soft_max=500,
        )
    dim3: bpy.props.IntProperty(
        name='Z Size',
        description='Size of the vector field in the Z dimension',
        default=10,
        min=1,
        soft_max=500,
        )
    world_size: bpy.props.FloatVectorProperty(
        name='World Size',
        description='Dimensions of the created vector field in the scene world (Z unused if 2D)',
        default=[5.0, 5.0, 5.0],
        min=0.00001,
        precision=2,
        size=3,
        )
    data_source: bpy.props.EnumProperty(
        items=(
            (
                'noise',
                'Generate Random (Noise)',
                'Sample vector data from Blender\'s basic built-in noise function',
                'RNDCURVE',
                0,
            ),
            (
                'random',
                'Generate Random (Uniform)',
                'Randomly generate each vector independently, uniformly from [-1, 1]',
                'NOCURVE',
                1,
            ),
            (
                'texture',
                'Sample Texture',
                'Sample vector data from a texture object',
                'TEXTURE',
                2,
            ),
        ),
        name='Data Source',
        description='Where to source/generate the data',
        default=0,
        )
    sample_scale: bpy.props.FloatVectorProperty(
        name='Sampled Scale',
        description='Amount to scale coords when sampling the data',
        default=[1.0, 1.0, 1.0],
        min=0,
        precision=2,
        size=3,
        )
    def texture_name_search(self, context, edit_text: str):
        return [t.name_full for t in bpy.data.textures]
    texture_source_name: bpy.props.StringProperty(
        name='Texture',
        description='Texture to sample for data (RGB used for XYZ)',
        search=texture_name_search,
        search_options={'SORT'},
        )
    vector_scale: bpy.props.FloatVectorProperty(
        name='Vector Scale',
        description='Multiplier for the resultant vector field\'s output',
        default=[1.0, 1.0, 1.0],
        precision=2,
        size=3,
        )
    vector_addend: bpy.props.FloatVectorProperty(
        name='Vector Offset',
        description='Offset for the resultant vector field\'s output',
        default=[0., 0., 0.],
        precision=2,
        size=3,
        )

    @classmethod
    def poll(cls, context):
        return context.scene is not None

    def execute(self, context):
        # if required, read texture to fail early if we must
        texture = None
        if self.data_source == 'texture':
            try:
                texture = bpy.data.textures[self.texture_source_name]
            except Exception:
                self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                    f'Texture "{self.texture_source_name}" doesn\'t exist')
                return {'CANCELLED'}

        # initialize/setup some vars
        size = [self.dim1, self.dim2, self.dim3]
        for i in range(self.dim_count, len(size)):
            size[i] = 1
        size = tuple(size)
        totalsize = np.prod(size)

        # generate random vector values
        rng = np.random.default_rng()
        data = np.zeros((totalsize, 3), dtype=np.float32)
        for x in range(size[0]):
            for y in range(size[1]):
                for z in range(size[2]):
                    if self.data_source == 'random':
                        v = rng.uniform(-1, 1, size=3) # simple as
                    else:
                        v = mathutils.Vector((
                            x * self.sample_scale[0],
                            y * self.sample_scale[1],
                            z * self.sample_scale[2]
                        ))
                        if self.data_source == 'noise':
                            v = np.array(mathutils.noise.noise_vector(
                                v, noise_basis='BLENDER'))
                        elif self.data_source == 'texture':
                            v = np.array(texture.evaluate(v))[:3]
                    i = x + y * self.dim1 + z * self.dim1 * self.dim2
                    data[i] = v * self.vector_scale + self.vector_addend

        # zero out any flat dimensions (usually just last one for 2D)
        world_size = list(self.world_size)
        for i in range(len(size)):
            if size[i] <= 1:
                data[:, i] *= 0
                world_size[i] = 0

        # create vector field (point cloud)
        pc = bpy.data.pointclouds.new("Vector Field Data")
        attr = pc.attributes.new(VFV_ATTR_VEC, type='FLOAT_VECTOR', domain='POINT')
        pc.resize(totalsize)
        set_vector_field_attributes(pc, data, size, world_size)

        # create scene object
        create_vector_field_object(context, pc, size=size, dims=tuple(world_size))

        # meander offstage
        return {'FINISHED'}

    def invoke(self, context, event):
        wm = context.window_manager
        return wm.invoke_props_dialog(self)

    def draw(self, context):
        layout = self.layout
        layout.operator_context = 'INVOKE_REGION_WIN'

        dim_header, dim_body = layout.panel(self.bl_idname + '_dim_props')
        dim_header.label(text='Dimensions')
        dim_body.prop(self, 'dim_count')
        if self.dim_count >= 1:
            dim_body.prop(self, 'dim1')
            if self.dim_count >= 2:
                dim_body.prop(self, 'dim2')
                if self.dim_count >= 3:
                    dim_body.prop(self, 'dim3')

        obj_header, obj_body = layout.panel(self.bl_idname + '_obj_props')
        obj_header.label(text='Object Properties')
        obj_body.prop(self, 'world_size')

        source_header, source_body = layout.panel(self.bl_idname + '_source_props')
        source_header.label(text='Data')
        # (don't allow user to select source here, done in menu!)
        # source_body.prop(self, 'data_source')
        match self.data_source:
            case 'random':
                pass # (it's so basic there's nothing to modify)
            case 'noise':
                source_body.prop(self, 'sample_scale')
            case 'texture':
                source_body.prop(self, 'texture_source_name')
                source_body.prop(self, 'sample_scale')
        source_body.prop(self, 'vector_scale')
        source_body.prop(self, 'vector_addend')

# ~~~~~~~~~~~~~~~~~~~~
#        Menus
# ~~~~~~~~~~~~~~~~~~~~

class VIEW3D_MT_vector_field_add(bpy.types.Menu):
    '''Contains operators by which vector field objects can be created'''
    bl_idname = 'VIEW3D_MT_vector_field_add'
    bl_label = 'From File'
    bl_icon = 'FILE_VOLUME'

    def draw(self, context):
        layout = self.layout
        layout.operator_context = 'INVOKE_REGION_WIN'
        # oper = layout.operator(AddVectorFieldGenerateOperator.bl_idname, text='Random', icon='SEQ_HISTOGRAM')
        oper = layout.operator_enum(AddVectorFieldGenerateOperator.bl_idname, property='data_source')
        layout.separator()
        oper = layout.operator(AddVectorFieldFromFileOperator.bl_idname, text='From File', icon='IMPORT')

def add_menu_func(self, context):
    layout = self.layout
    layout.operator_context = 'INVOKE_REGION_WIN'

    layout.separator()

    layout.menu('VIEW3D_MT_vector_field_add', text='Vector Field', icon='FILE_VOLUME')

# ~~~~~~~~~~~~~~~~~~~~
#     Registration
# ~~~~~~~~~~~~~~~~~~~~

classes = [
    AddVectorFieldFromFileOperator,
    AddVectorFieldGenerateOperator,
    VIEW3D_MT_vector_field_add,
]

def register_operators():
    for c in classes:
        bpy.utils.register_class(c)

    bpy.types.VIEW3D_MT_add.append(add_menu_func)

def unregister_operators():
    for c in classes:
        bpy.utils.unregister_class(c)

    bpy.types.VIEW3D_MT_add.remove(add_menu_func)