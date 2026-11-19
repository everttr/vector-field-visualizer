import addon_utils
import warnings
from .. import bl_info

# ~~~~~~~~~~~~~~~~~~~~
#      Constants
# ~~~~~~~~~~~~~~~~~~~~

# Add-on name
VFV_ADDON_NAME = bl_info.get('name')

# Point cloud vector value attribute name
VFV_ATTR_VEC = 'value'

# Vector field grid visualizer node group name
VFV_NG_GRID_VISUALIZER = 'Vector Grid on Points'


# ~~~~~~~~~~~~~~~~~~~~
#      Variables
# ~~~~~~~~~~~~~~~~~~~~

VFV_NODE_GROUPS = {}

# ~~~~~~~~~~~~~~~~~~~~
#      Functions
# ~~~~~~~~~~~~~~~~~~~~

def get_this_addon():
	mods = [m for m in addon_utils.modules() if m.bl_info.get('name') == VFV_ADDON_NAME]
	if len(mods) == 0:
		raise Error(f'Could not find addon "{VFV_ADDON_NAME}", even though that\'s what\' running this')
	if len(mods) > 1:
		warnings.warn(f'When searching for addon "{VFV_ADDON_NAME}" found more than one ({len(m)}), choosing the first')
	return mods[0]
