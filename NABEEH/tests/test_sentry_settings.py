"""Exercise Settings callbacks against temporary YAML, SQLite and a camera double."""
import base64
from contextlib import closing
from shutil import copytree
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src import config
from src.dashboard import common, data, settings, wall
from src.features import limits
from src.features.zones import load_zones


class OperatorState(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    local = tmp_path / 'config'
    copytree(config.CONFIG_DIR, local)
    monkeypatch.setenv('SENTRY_DASHBOARD_PROFILE', 'live')
    monkeypatch.setattr(config, 'CONFIG_DIR', local)
    monkeypatch.setattr(data, 'DB_PATH', tmp_path / 'operator.sqlite3')
    monkeypatch.setattr(data, '_prepared', None)
    state = OperatorState()
    captures = []
    image = np.full((540, 960, 3), 180, dtype=np.uint8)
    runtime = SimpleNamespace(reconcile=captures.append, status=lambda camera: {'state':'disconnected'},
                              latest=lambda camera: SimpleNamespace(image=image) if camera=='cam04' else None)
    monkeypatch.setattr(data, 'runtime', lambda: runtime)
    common.site.clear()
    wall.settings.clear()
    yield state, runtime, captures
    common.site.clear()
    wall.settings.clear()


def test_settings_actions_apply_to_live_config(isolated, monkeypatch):
    state, runtime, captures = isolated
    monkeypatch.setattr(settings, 'st', SimpleNamespace(session_state=state))
    original_zones = data.zones()
    assert common.site()['cameras']['cam04']['name'] == 'Hikvision 1'
    state['name'] = 'West'
    settings.rename_camera('cam04','name')
    assert common.site()['cameras']['cam04']['name'] == 'West'
    settings.add_group('Balcony')
    settings.add_camera('East', 'Balcony','rtsp://192.0.2.123:554/Streaming/Channels/102')
    assert data.site()['cameras']['cam06']['name'] == 'East'
    state['group'] = 'Balcony'
    settings.move_camera('cam04','group')
    state['group'] = 'Gates'
    settings.rename_group('Balcony','group')
    state.update(count=2, camera='cam06')
    settings.group_max('Gates','count')
    settings.camera_max('cam04','count')
    settings.default_max('area','count')
    settings.set_main('cam06')
    settings.group_main('Gates','camera')
    site = data.site()
    assert limits.group_of(site,'cam04') == 'Gates'
    assert limits.group_limit(site,'Gates') == limits.camera_limit(site,'cam04') == limits.default_limit(site,'area') == 2
    assert site['main'] == site['groups']['Gates']['main'] == 'cam06'
    state['on'] = True
    settings.set_recording(['cam04','cam06'],'Gates','on')
    assert {cam for cam,e in captures[-1].items() if e.get('recording')} == {'cam04','cam06'}
    state['on'] = False
    settings.set_recording(['cam04','cam06'],'Gates','on')
    assert not any(e.get('recording') for e in captures[-1].values())
    # The editor uses the latest raw image and reports its unscaled source coordinates.
    jpg, width, height = settings.still('cam04', 'test-source')
    rendered = cv2.imdecode(np.frombuffer(base64.b64decode(jpg.split(',')[1]), np.uint8), cv2.IMREAD_COLOR)
    assert width == 960 and height == 540 and rendered.shape == (540,960,3)
    assert settings.still('cam06', 'test-source') is None
    points = [[1,1],[20,1],[20,30],[1,30]]
    state['name'] = 'Entry'
    prior_zones = wall.settings()[0]['density'].get('cam06')
    assert not prior_zones
    settings.save_area('cam06',points,'name','count',None)
    zone = 'cam06_density_1'
    assert data.zones()[zone] == {'points':points, 'label':'Entry','max_people':2}
    assert wall.settings()[0]['density']['cam06'][0].name == zone
    points[1] = [22,1]
    settings.save_area('cam06',points,'name','count',zone)
    state.update(name='Gate', count=1)
    settings.rename_area(zone,'name'); settings.area_max(zone,'count')
    actual = load_zones('density')['cam06'][0]
    assert actual.label == 'Gate' and actual.max_people == 1
    assert np.array_equal(actual.points,points)
    settings.remove_area(zone)
    assert data.zones() == original_zones
    settings.save_area('cam06',points,'name','count',None)
    settings.remove_camera('cam06')
    assert 'cam06' not in data.site()['cameras'] and data.zones() == original_zones and 'cam06' not in captures[-1]
    assert data.site().get('main') != 'cam06'
    settings.remove_group('Gates')
    assert 'Gates' not in data.site().get('groups',{}) and not data.site()['cameras']['cam04'].get('area')
    settings.add_camera('Replacement', settings.NO_GROUP,'rtsp://192.0.2.123:554/Streaming/Channels/102')
    assert 'cam07' in data.site()['cameras']
    with closing(data.connect()) as con:
        assert con.execute('SELECT COUNT(*) FROM live_frames').fetchone() == (0,)


def test_rejected_source_with_credentials_never_saved_or_echoed(isolated, monkeypatch):
    state, _, captures = isolated
    monkeypatch.setattr(settings, 'st', SimpleNamespace(session_state=state))
    first = data.site()
    secret = 'test-secret-marker'
    settings.add_camera('invalid', settings.NO_GROUP, f'rtsp://viewer:{secret}@192.0.2.1/Streaming/Channels/101')
    assert data.site() == first and not captures
    assert state.set_error and secret not in state.set_error
    assert secret not in (config.CONFIG_DIR / 'cameras.yaml').read_text()


def test_settings_page_widgets_persist_changes(isolated):
    from streamlit.testing.v1 import AppTest
    # The module was imported by the callback tests outside this AppTest session.
    # Register its v2 drawing component in the session's component manager.
    script = "from importlib import reload\nfrom src.dashboard import settings\nreload(settings).page()"
    at = AppTest.from_string(script).run(timeout=15)
    assert not at.exception
    at.text_input(key='cam_name_cam04_v0').set_value('North Camera').run()
    assert not at.exception and data.site()['cameras']['cam04']['name'] == 'North Camera'
    at.toggle(key='all_rec_v1').set_value(True).run()
    assert not at.exception and all(e['recording'] for e in data.site()['cameras'].values())


def test_canonical_sources_and_reserved_group_names(isolated, monkeypatch):
    state, _, actions = isolated
    monkeypatch.setattr(settings, 'st', SimpleNamespace(session_state=state))
    first = data.site()
    settings.add_group(limits.NO_GROUP)
    assert state.set_error and data.site() == first
    state['new_group'] = limits.NO_GROUP
    settings.rename_group('Observation','new_group')
    assert state.set_error and data.site() == first
    for source in ('rtsp://192.168.1.101/Streaming/Channels/101/', 'rtsp://192.0.2.123:0/Streaming/Channels/101'):
        settings.add_camera('Invalid', settings.NO_GROUP, source)
        assert state.set_error and data.site() == first
    settings.add_camera('Invalid', settings.NO_GROUP, 'test-secret-marker@192.0.2.1')
    assert state.set_error and 'test-secret-marker' not in state.set_error and not actions
