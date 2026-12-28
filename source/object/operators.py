import bpy
import numpy as np
import mathutils
from pathlib import Path
from enum import StrEnum
from ..globals import *

# ~~~~~~~~~~~~~~~~~~~~
#       Helpers
# ~~~~~~~~~~~~~~~~~~~~

def create_vector_field_object(
    context: bpy.types.Context,
    pc: bpy.types.PointCloud,
    size: tuple[int],
    dims: tuple[float],
    grid_visualizer: bool=True
) -> bpy.types.Object:
    # create & place new object linked with created data
    obj = bpy.data.objects.new('Vector Field', pc)
    context.scene.collection.objects.link(obj)
    obj.location = context.scene.cursor.location.copy()

    # set custom properties as required
    vfhandler_from_pc_new(obj, pc, size, dims, context=None)

    # optionally add visualization modifiers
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
    coords = calc_coordinate_grid_arr(world_size, size)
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

def poll_vector_field_active(context: bpy.types.Context) -> bool:
    '''Whether vector field management options can be visible based on the given context'''
    # must be in object mode
    if context.mode != 'OBJECT':
        return False
    # active object must be a valid vector field
    vf = get_obj_vector_field(context.object, context=None)
    if vf is None:
        return False
    return True

# ~~~~~~~~~~~~~~~~~~~~
#      Operators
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
        default='//',
        options={'PATH_SUPPORTS_BLEND_RELATIVE'},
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
        path = Path(bpy.path.abspath(self.file_path))
        try:
            f = path.open('rt')
        except:
            self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                f'Input file "{path.name}" cannot be opened')
            return {'CANCELLED'}

        data = None
        size = None
        totalsize = None
        dim = None

        with f:
            if path.name.endswith('.csv'):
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
                        'Input file\'s first line should start be dimension specifications, '
                        f'instead got "{f'{dimLine[:30]}...' if len(dimLine) > 30 else dimLine}"')
                    return {'CANCELLED'}
                if len(size) < 2 or len(size) > 3:
                    self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                        'Input file should specify either 2 or 3 dimensions, '
                        f'instead got {len(size)}')
                    return {'CANCELLED'}
                # check for flat dimensions (ensure it's 2D+)
                nonflat_dims = 0
                for s in size:
                    if s > 1:
                        nonflat_dims += 1
                if nonflat_dims < 2:
                    self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                        f'Input file specified {nonflat_dims} non-flat (size>1) '
                        'dimensions, a minimum of 2 are required')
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
                    f'File type "{path.name[path.name.rfind('.'):]}" unsupported')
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
        options={'SKIP_SAVE'}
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
        # check for flat dimensions (ensure it's 2D+)
        nonflat_dims = 0
        for s in size:
            if s > 1:
                nonflat_dims += 1
        if nonflat_dims < 2:
            self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                f'Only {nonflat_dims} non-flat (size>1) '
                'dimensions given, a minimum of 2 are required')
            return {'CANCELLED'}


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
        if dim_body is not None:
            dim_body.prop(self, 'dim_count')
            if self.dim_count >= 1:
                dim_body.prop(self, 'dim1')
                if self.dim_count >= 2:
                    dim_body.prop(self, 'dim2')
                    if self.dim_count >= 3:
                        dim_body.prop(self, 'dim3')

        obj_header, obj_body = layout.panel(self.bl_idname + '_obj_props')
        obj_header.label(text='Object Properties')
        if obj_body is not None:
            obj_body.prop(self, 'world_size')

        source_header, source_body = layout.panel(self.bl_idname + '_source_props')
        source_header.label(text='Data')
        if source_body is not None:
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

class ExportVectorField(bpy.types.Operator):
    '''Export vector field data to a .csv file'''
    bl_idname = 'vector_field.vector_field_export_to_csv'
    bl_label = 'Export Vector Field'
    bl_options = {'REGISTER'}

    file_path: bpy.props.StringProperty(
        name='File Path',
        description='Path to save vector field data to',
        default='//vector_field.csv',
        subtype='FILE_PATH',
        options={'OUTPUT_PATH','PATH_SUPPORTS_BLEND_RELATIVE'},
        )
    overwrite: bpy.props.BoolProperty(
        name='Overwrite',
        description='Overwrite file if it already exists',
        default=False,
        options={'SKIP_SAVE'},
        )

    @classmethod
    def poll(cls, context):
        return poll_vector_field_active(context)

    def execute(self, context):
        # parse the vector field object
        vf = get_obj_vector_field(context.object, context)
        if vf is None:
            self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                f'No active vector field to export')
            return {'CANCELLED'}

        # check the desired output path
        path = Path(bpy.path.abspath(self.file_path))
        if path.exists() and not self.overwrite:
            self.report({'ERROR', 'OPERATOR'},
                f'No file saved; disallowed from overwriting existing file "{path.name}"')
            return {'CANCELLED'}

        # retrieve data from vector field
        data_wrangler = vf.cache_data(VFV_ATTR_VEC, context)
        data = data_wrangler.tensor
        size = vf.size
        if size[2] == 1:
            size = (size[0], size[1])
        dim_count = len(size)
        totalsize = np.prod(size)
        data = data.reshape((totalsize, 3))
        if dim_count == 2:
            data = data[:, :2]

        # open & write to file
        try:
            f = path.open('wt')
        except:
            self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                f'Cannot open/create output file "{path.name}"')
            return {'CANCELLED'}
        with f:
            # dimensions line
            s = ''
            for i in range(dim_count):
                s += str(size[i])
                if i < dim_count-1:
                    s += ','
            f.write(f'{s}\n')
            # data lines
            for v in data:
                s = ''
                for i in range(dim_count):
                    s += str(v[i])
                    if i < dim_count-1:
                        s += ','
                f.write(f'{s}\n')

        # leave with a bow
        self.report({'INFO', 'OPERATOR'},
            f'Vector field data successfully saved to "{path.name}"')
        return {'FINISHED'}

    def invoke(self, context, event):
        wm = context.window_manager
        return wm.invoke_props_dialog(self)

    def draw(self, context):
        layout = self.layout
        layout.operator_context = 'INVOKE_REGION_WIN'

        layout.label(text='Export Options')
        layout.prop(self, 'file_path')
        layout.prop(self, 'overwrite')

class VectorFieldAddModifier(bpy.types.Operator):
    '''Add a data-modification modifier to the vector field'''
    bl_idname = 'vector_field.vector_field_modifier_add'
    bl_label = 'Add Modifier to Vector Field'
    bl_options = {'REGISTER', 'UNDO'}

    mod_type: bpy.props.EnumProperty(
        items=(
            (
                'uniform',
                'Add Modifier (Uniform)',
                'Add modifier which alters vector data uniformly',
                0,
            ),
            (
                'noise',
                'Add Modifier (Noise)',
                'Add modifier which alters vector data based on noise',
                1,
            ),
        ),
        name='Modifier Type',
        description='Which modifier to add to the vector field',
        default=0,
        options={'SKIP_SAVE'}
        )

    @classmethod
    def poll(cls, context):
        return poll_vector_field_active(context)

    def execute(self, context):
        # just check if it's a vector field
        obj = context.object
        vf = get_obj_vector_field(obj, context=None)
        if vf is None:
            self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                f'Object is not a vector field, modifier cannot be applied')
            return {'CANCELLED'}

        # retrieve the modifier we're going to add
        match self.mod_type:
            case 'uniform':
                modifier_path = VFV_NG_MOD_UNIFORM
            case 'noise':
                modifier_path = VFV_NG_MOD_NOISE
        node_group = VFV_NODE_GROUPS[modifier_path]
        if node_group is None:
            self.report({'ERROR', 'OPERATOR'},
                f'Node group "{modifier_path}" from plugin library not found')
            return {'CANCELLED'}

        # place new modifier right before the first vector grid visualizer
        # (if one exists, we want it to show the eponymous modifications)
        i = 0
        while i < len(obj.modifiers):
            m = obj.modifiers[i]
            if (m.type == 'NODES' and
               (m.node_group.name_full
                == VFV_NODE_GROUPS[VFV_NG_GRID_VISUALIZER].name_full)
            ):
                break
            i += 1
        m = obj.modifiers.new('Vector Field Modifier', 'NODES')
        m.node_group = node_group
        obj.modifiers.move(len(obj.modifiers)-1, i)

        # leave without much fanfare
        return {'FINISHED'}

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
#        Panels
# ~~~~~~~~~~~~~~~~~~~~

class VIEW3D_PT_vector_field_management(bpy.types.Panel):
    '''Allows management of the streamline visualizations of vector fields'''
    bl_idname = 'VIEW3D_PT_vector_field_management'
    bl_label = 'Vector Field Management'
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'data'
    bl_icon = 'FILE_VOLUME'

    @classmethod
    def poll(cls, context) -> bool:
        obj = context.active_object
        if not obj:
            return False
        if not get_obj_vector_field(obj, context=None):
            return False
        return True

    def draw(self, context):
        layout = self.layout
        obj = context.active_object
        vf = get_obj_vector_field(obj, context=None)

        i_header, i_body = layout.panel(self.bl_idname + '_info', default_closed=True)
        i_header.label(text='Info')
        if i_body is not None:
            col = i_body.column(align=True)
            split = col.split(factor=0.3)
            split.label_markdown(text=f'**Object**')
            split.label(text=obj.name)
            split = col.split(factor=0.3)
            split.label_markdown(text=f'**Data**')
            split.label(text=obj.data.name)
            split = col.split(factor=0.3)
            split.label_markdown(text=f'**Size**')
            split.label(text=str(vf.size))

        m_header, m_body = layout.panel(self.bl_idname + '_modify')
        m_header.label(text='Modify')
        if m_body is not None:
            m_list = m_body.column(align=True)
            m_list.operator_enum(VectorFieldAddModifier.bl_idname, property='mod_type')

        e_header, e_body = layout.panel(self.bl_idname + '_export', default_closed=True)
        e_header.label(text='Export')
        if e_body is not None:
            e_ops = e_body.column(align=True)
            e_ops.operator(ExportVectorField.bl_idname, text='Export to CSV', icon='EXPORT')
            # maybe more to come? in terms of animating values or something?

# ~~~~~~~~~~~~~~~~~~~~
#     Registration
# ~~~~~~~~~~~~~~~~~~~~

classes = [
    AddVectorFieldFromFileOperator,
    AddVectorFieldGenerateOperator,
    ExportVectorField,
    VectorFieldAddModifier,
    VIEW3D_MT_vector_field_add,
    VIEW3D_PT_vector_field_management,
]

def register_operators():
    for c in classes:
        bpy.utils.register_class(c)

    bpy.types.VIEW3D_MT_add.append(add_menu_func)

def unregister_operators():
    for c in classes:
        bpy.utils.unregister_class(c)

    bpy.types.VIEW3D_MT_add.remove(add_menu_func)