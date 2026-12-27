"""Read the same active-project registry as WebUI; never creates or selects one.

Only this small resolver runs before legacy BAT tools. A missing registry means
the default project; malformed or unregistered IDs fail closed.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys


def resolve(root):
    root = Path(root).resolve()
    registry = root / 'webui/.runtime/projects.json'
    first_launch = False
    try:
        text = registry.read_text(encoding='utf-8-sig')
    except FileNotFoundError:
        first_launch = True
        project = {'id': 'default', 'name': '默认项目'}
    else:
        record = json.loads(text)
        projects = record.get('projects')
        if (not isinstance(projects, list) or
                any(not isinstance(item, dict) or not isinstance(item.get('id'), str) or
                    not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,47}', item['id']) or
                    re.fullmatch(r'con|prn|aux|nul|com[1-9]|lpt[1-9]', item['id']) for item in projects) or
                len({item['id'] for item in projects}) != len(projects)):
            raise ValueError('Invalid project registry; reopen WebUI project selection')
        active = record.get('activeId')
        if not isinstance(active, str) or not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,47}', active):
            raise ValueError('Invalid active project ID; reopen WebUI project selection')
        matches = [item for item in projects if item['id'] == active]
        if len(matches) != 1:
            raise ValueError('Active project is not registered; reopen WebUI project selection')
        project = matches[0]
    workspace = root / ('workspace' if project['id'] == 'default' else 'workspaces/' + project['id'])
    directories = [workspace] + [workspace / name for name in (
        'data_src', 'data_dst', 'model', 'xseg_model', '.webui', 'data_src/aligned',
        'data_dst/aligned', 'data_dst/merged', 'data_dst/merged_mask')]
    if project['id'] != 'default':
        directories.insert(0, workspace.parent)
    for directory in directories:
        if (directory.is_symlink() or (hasattr(directory, 'is_junction') and directory.is_junction())
                or (directory.exists() and not directory.is_dir())):
            raise ValueError('Invalid or redirected project directory')
    if not first_launch and not workspace.is_dir():
        raise ValueError(f'Registered project directory missing. Restore it at {workspace}')
    if not workspace.resolve().is_relative_to(root):
        raise ValueError('Active workspace escapes the project')
    return {'id': project['id'], 'name': project.get('name', project['id']), 'workspace': str(workspace)}


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--field', choices=('workspace', 'id', 'bat', 'json'), default='json')
    args = parser.parse_args()
    try:
        value = resolve(args.root)
        shown = os.environ.get('DFL_MENU_PROJECT_ID')
        if shown and value['id'] != shown:
            raise ValueError('Active project changed since the menu was shown. Select the tool again.')
        print(json.dumps(value, ensure_ascii=False) if args.field == 'json' else
              value['id'] + '|' + value['workspace'] if args.field == 'bat' else value[args.field])
    except Exception as error:
        print('Active-project resolution failed: ' + str(error), file=sys.stderr)
        sys.exit(2)
