"""MapLibre GL component for historical demand and forecast maps.

The CARTO credential is consumed only by the FastAPI proxy. It is never sent
as a component argument or embedded in frontend code.
"""
from __future__ import annotations

import json
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import streamlit as st


def _walk(value, transform):
    if isinstance(value, dict):
        return {key: _walk(item, transform) for key, item in value.items()}
    if isinstance(value, list):
        return [_walk(item, transform) for item in value]
    return transform(value)


def _rewrite_carto_url(value, proxy_origin: str):
    if isinstance(value, str):
        parsed = urlsplit(value)
        provider = {
            "basemaps.cartocdn.com": "basemaps",
            "tiles.basemaps.cartocdn.com": "tiles",
        }.get((parsed.hostname or "").lower())
        if provider:
            query = urlencode([
                (key, val) for key, val in parse_qsl(parsed.query, keep_blank_values=True)
                if key.lower() not in {"key", "apikey", "api_key", "access_token"}
            ])
            return urlunsplit((
                urlsplit(proxy_origin).scheme, urlsplit(proxy_origin).netloc,
                f"/carto/{provider}{parsed.path}", query, "",
            ))
    return value


def _rewrite_style_urls(style: dict, proxy_origin: str) -> dict:
    """Rewrite every CARTO resource to an absolute same-API-origin proxy URL."""
    return _walk(style, lambda value: _rewrite_carto_url(value, proxy_origin))


@st.cache_resource
def _component():
    return st.components.v2.component(
        "cabcast_demand_maplibre",
        html='<div class="cabcast-map-root"></div>',
        css="""
        @import url('https://unpkg.com/maplibre-gl@5.6.2/dist/maplibre-gl.css');
        .cabcast-map-root { width:100%; height:600px; min-height:480px; border-radius:14px; overflow:hidden; background:#e8eff1; position:relative; }
        .cabcast-map-root .maplibregl-ctrl-attrib { font: 10px/1.4 Arial,sans-serif; }
        .cabcast-map-root .maplibregl-popup-content { font: 13px/1.45 Arial,sans-serif; border-radius:8px; }
        .cabcast-map-legend { position:absolute; left:12px; bottom:12px; z-index:2; display:flex; align-items:center; gap:9px; flex-wrap:wrap; max-width:calc(100% - 150px); padding:8px 10px; border:1px solid #d3dde1; border-radius:8px; background:rgba(255,255,255,.94); color:#263b45; font:11px/1.35 Arial,sans-serif; pointer-events:none; box-shadow:0 1px 4px rgba(16,40,50,.12); }
        .cabcast-map-legend b { font-size:11px; }
        .cabcast-map-legend span { display:inline-flex; align-items:center; gap:4px; white-space:nowrap; }
        .cabcast-map-legend i { width:9px; height:9px; border-radius:50%; border:1px solid rgba(20,50,60,.14); }
        .cabcast-map-legend small { color:#566972; font-size:10px; }
        @media(max-width:700px){ .cabcast-map-root {height:500px; min-height:430px;} }
        """,
        js=r"""
        import maplibregl from 'https://esm.sh/maplibre-gl@5.6.2';
        export default function(component) {
          const root=component.parentElement.querySelector('.cabcast-map-root');
          const d=component.data||{};
          root.replaceChildren();
          if(!d.ready){root.innerHTML='<div style="padding:24px;color:#263b45">'+(d.message||'Map unavailable')+'</div>';return;}
          const map=new maplibregl.Map({container:root,style:d.styleUrl,center:[-73.91,40.72],zoom:9.15,
            maxBounds:[[-74.32,40.45],[-73.58,41.02]], attributionControl:true});
          const legend=document.createElement('div');legend.className='cabcast-map-legend';legend.innerHTML='<b>'+escapeHtml(d.valueLabel||'Pickups')+'</b><span><i style="background:#2878b5"></i>Lower</span><span><i style="background:#27b9be"></i>Moderate</span><span><i style="background:#f4d35e"></i>High</span><span><i style="background:#e88432"></i>Peak</span><span><i style="background:#dbe3e7"></i>No records</span>'+(d.highlightedIds&&d.highlightedIds.length?'<span><i style="background:#fff;border:2px solid #d28b00"></i>Priority zone</span>':'')+'<small>Log color scale</small>';root.appendChild(legend);
          const popup=new maplibregl.Popup({closeButton:false,closeOnClick:false});
          let tileErrorShown=false;
          map.addControl(new maplibregl.NavigationControl({showCompass:false}),'top-right');
          map.on('load',()=>{
            map.addSource('taxi-zones',{type:'geojson',data:d.geojson});
            map.addLayer({id:'zones-fill',type:'fill',source:'taxi-zones',paint:{
              'fill-color':['case',['==',['get','pickup_count'],null],'#dbe3e7',
                ['interpolate',['linear'],['ln',['+',1,['get','pickup_count']]],
                  0,'#2878b5',4,'#27b9be',8,'#f4d35e',12,'#e88432']],
              'fill-opacity':0.82}});
            map.addLayer({id:'zones-outline',type:'line',source:'taxi-zones',paint:{'line-color':'#ffffff','line-width':0.7}});
            if(d.highlightedIds&&d.highlightedIds.length)map.addLayer({id:'zones-priority',type:'line',source:'taxi-zones',paint:{'line-color':'#d28b00','line-width':2.2},filter:['in',['get','LocationID'],['literal',d.highlightedIds]]});
            map.addLayer({id:'zones-selected',type:'line',source:'taxi-zones',paint:{'line-color':'#102a43','line-width':3},filter:['==',['get','LocationID'],d.selectedId||-1]});
            map.on('mousemove','zones-fill',e=>{
              map.getCanvas().style.cursor='pointer'; const p=e.features[0].properties;
              popup.setLngLat(e.lngLat)
                .setHTML('<b>'+escapeHtml(p.Zone)+'</b><br>'+escapeHtml(p.Borough)+'<br>'+escapeHtml(d.valueLabel||'Pickups')+': '+Number(p.pickup_count||0).toLocaleString()).addTo(map);
            });
            map.on('mouseleave','zones-fill',()=>{map.getCanvas().style.cursor='';popup.remove();});
            map.on('click','zones-fill',e=>{const p=e.features[0].properties;component.setStateValue('selected_zone',{id:Number(p.LocationID),name:p.Zone,borough:p.Borough,pickups:Number(p.pickup_count||0)});});
            const bounds=new maplibregl.LngLatBounds(); d.bounds.forEach(x=>bounds.extend(x)); map.fitBounds(bounds,{padding:28,duration:0,maxZoom:10});
          });
          map.on('error',e=>{if(e.error&&!tileErrorShown){tileErrorShown=true;const raw=String(e.error.message||'');const lower=raw.toLowerCase();const status=e.error.status||e.error.statusCode||(lower.match(/\b(401|403|404|429|500|502|503|504)\b/)||[])[1];const area=/sprite/.test(lower)?'sprite':(/glyph|font/.test(lower)?'font':(/tile/.test(lower)?'tile':'rendering'));const safe=raw.replace(/https?:\/\/[^\s"'<>]+/gi,'[remote resource]').replace(/([?&](?:key|apikey|api_key)=)[^&\s"'<>]+/gi,'$1[redacted]').slice(0,120);const note=document.createElement('div');note.setAttribute('role','status');note.style.cssText='position:absolute;left:12px;right:48px;top:12px;padding:10px 12px;border-radius:8px;background:#fff8e8;color:#493b20;border:1px solid #ead49f;font:13px/1.4 Arial,sans-serif';note.textContent='CARTO basemap '+area+' resource could not be loaded'+(status?' (HTTP '+status+')':'')+(safe?' — '+safe:'')+'. Official taxi-zone polygons remain available; check CARTO configuration or network access.';root.appendChild(note);}});
          function escapeHtml(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
        }
        """,
    )


def render_demand_map(
    st, *, geojson: str, selected_zone_id: int | None,
    api_url: str,
    component_key: str = "cabcast-demand-map", value_label: str = "Pickups",
    highlighted_zone_ids=(),
):
    try:
        if not api_url:
            raise ValueError("Forecast API base URL is not configured")
        style_url = f"{api_url.rstrip('/')}/carto/basemaps/gl/voyager-gl-style/style.json"
        features = json.loads(geojson).get("features", [])
        bounds = []
        for feature in features:
            bounds.extend(_coordinates_bounds(feature.get("geometry", {}).get("coordinates", [])))
        component = _component()
        return component(
            data={"ready": True, "styleUrl": style_url, "geojson": json.loads(geojson),
                  "selectedId": selected_zone_id, "bounds": bounds,
                  "valueLabel": value_label,
                  "highlightedIds": [int(zone) for zone in highlighted_zone_ids]},
            key=component_key,
            default={"selected_zone": None},
            on_selected_zone_change=lambda: None,
        )
    except Exception:
        message = "Map unavailable: CARTO configuration or basemap proxy could not be initialized."
        component = _component()
        component(data={"ready": False, "message": message}, key=component_key,
                  default={"selected_zone": None}, on_selected_zone_change=lambda: None)
        return None


def _coordinates_bounds(value):
    if not value:
        return []
    if isinstance(value[0], (int, float)):
        return [[float(value[0]), float(value[1])]]
    points = []
    for child in value:
        points.extend(_coordinates_bounds(child))
    return points
