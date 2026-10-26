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
import numpy as np
import mathutils

# ~~~~~~~~~~~~~~~~~~~~
#       Globals
# ~~~~~~~~~~~~~~~~~~~~

# Point Cloud Vector Value Attribute Name
VFV_ATTR_VEC = 'value'


# ~~~~~~~~~~~~~~~~~~~~
#      Operations
# ~~~~~~~~~~~~~~~~~~~~

class AddVectorFieldFromFileOperator(bpy.types.Operator):
    '''Add a vector field object with data loaded from disc'''
    bl_idname = 'object.vector_field_from_file_add'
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
        default=[1.0, 1.0, 1.0],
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
                    size = [int(n.strip()) for n in dimLine.split(',', 3)]
                except ValueError:
                    self.report({'ERROR', 'ERROR_INVALID_INPUT', 'OPERATOR'},
                        'Input file\'s first line should start be dimension specifications,'
                        f'instead got "{f'{dimLine[:30]}...' if len(dimLine) > 30 else dimLine}"')
                    return {'CANCELLED'}
                totalsize = np.prod(size)
                dim = len(size)

                # parse all the individual vectors
                data = np.zeros((totalsize, dim))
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

        # create vector field (point cloud)
        pc = bpy.data.pointclouds.new("Vector Field Data")
        attr = pc.attributes.new(VFV_ATTR_VEC, type='FLOAT_VECTOR', domain='POINT')
        pc.resize(totalsize)
        for x in range(size[0]):
            for y in range(size[1]):
                for z in range(size[2]) if len(size) >= 2 else {0}:
                    i = x + y * size[1] + (z * size[1] * size[2] if len(size) >= 2 else 0)
                    point = pc.points[i]
                    point.co = mathutils.Vector( \
                        [x / (size[0] - 1) * self.world_size[0], \
                         y / (size[1] - 1) * self.world_size[1], \
                         z / (size[2] - 1) * self.world_size[2] if len(size) >= 2 else 0] \
                         )
                    point.radius = 0.1 # just so density is visible at a normal scale
                    attr.data[i].vector = mathutils.Vector( \
                        [data[i,0] * self.vec_scale[0], \
                         data[i,1] * self.vec_scale[1], \
                         data[i,2] * self.vec_scale[2]] \
                         )

        # create & place new object linked with created data
        obj = bpy.data.objects.new("Vector Field", pc)
        context.scene.collection.objects.link(obj)
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # TODO: set active object
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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

class AddVectorFieldRandomOperator(bpy.types.Operator):
    '''Add a new vector field object with randomized values'''
    bl_idname = 'object.vector_field_random_add'
    bl_label = 'Add Vector Field (Random)'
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
        default=[1.0, 1.0, 1.0],
        min=0.00001,
        precision=2,
        size=3,
        )

    @classmethod
    def poll(cls, context):
        return context.scene is not None

    def execute(self, context):
        # initialize/setup some vars
        totalsize = self.dim1 * self.dim2 * self.dim3 if self.dim_count >= 2 else 0

        # create vector field (point cloud)
        import random
        random.seed()
        pc = bpy.data.pointclouds.new("Vector Field Data")
        attr = pc.attributes.new(VFV_ATTR_VEC, type='FLOAT_VECTOR', domain='POINT')
        pc.resize(totalsize)
        for x in range(self.dim1):
            for y in range(self.dim2):
                for z in range(self.dim3) if self.dim_count >= 2 else {0}:
                    i = x + y * self.dim2 \
                        + (z * self.dim2 * self.dim3 if self.dim_count >= 2 else 0)
                    point = pc.points[i]
                    point.co = mathutils.Vector( \
                        [x / (self.dim1 - 1) * self.world_size[0], \
                         y / (self.dim2 - 1) * self.world_size[1], \
                         z / (self.dim3 - 1) \
                            * self.world_size[2] if self.dim_count >= 2 else 0] \
                         )
                    point.radius = 0.1 # just so density is visible at a normal scale
                    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
                    # TODO: implement actual noise!
                    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
                    attr.data[i].vector = mathutils.Vector( \
                        [random.uniform(-1, 1), \
                         random.uniform(-1, 1), \
                         random.uniform(-1, 1)] \
                         )

        # create & place new object linked with created data
        obj = bpy.data.objects.new("Vector Field", pc)
        context.scene.collection.objects.link(obj)
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # TODO: set active object
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

        return {'FINISHED'}

    def invoke(self, context, event):
        wm = context.window_manager
        return wm.invoke_props_dialog(self)

    def draw(self, context):
        layout = self.layout
        layout.operator_context = 'INVOKE_REGION_WIN'

        dim_header, dim_body = layout.panel('object.vector_field_random_add.dim_props')
        dim_header.label(text='Dimensions')
        dim_body.prop(self, 'dim_count')
        if self.dim_count >= 1:
            dim_body.prop(self, 'dim1')
        if self.dim_count >= 2:
            dim_body.prop(self, 'dim2')
        if self.dim_count >= 3:
            dim_body.prop(self, 'dim3')

        obj_header, obj_body = layout.panel('object.vector_field_random_add.obj_props')
        obj_header.label(text='Object Properties')
        obj_body.prop(self, 'world_size')

        rand_header, rand_body = layout.panel('object.vector_field_random_add.rand_props')
        rand_header.label(text='Random Properties')
        rand_body.label(text='[to be implemented!]')

# ~~~~~~~~~~~~~~~~~~~~
#        Menus
# ~~~~~~~~~~~~~~~~~~~~

class VIEW3D_MT_vector_field_add(bpy.types.Menu):
    bl_idname = 'VIEW3D_MT_vector_field_add'
    bl_label = 'From File'
    bl_icon = 'FILE_VOLUME'

    def draw(self, context):
        layout = self.layout
        layout.operator_context = 'INVOKE_REGION_WIN'
        oper = layout.operator('object.vector_field_from_file_add', text='From File', icon='IMPORT')
        oper = layout.operator('object.vector_field_random_add', text='Random', icon='SEQ_HISTOGRAM')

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
    AddVectorFieldRandomOperator,
    VIEW3D_MT_vector_field_add,
]

def register():
    for c in classes:
        bpy.utils.register_class(c)

    bpy.types.VIEW3D_MT_add.append(add_menu_func)

    print('registered!')

def unregister():
    from bpy.utils import unregister_class
    for c in classes:
        bpy.utils.unregister_class(c)

    bpy.types.VIEW3D_MT_add.remove(add_menu_func)

    print('unregistered!')

if __name__ == '__main__':
    register()