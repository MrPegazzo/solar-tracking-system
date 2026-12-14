import numpy as np
import streamlit as st
import plotly.graph_objects as go

# Solar Tracking Photovoltaic System
# Web adaptation of the supplied dual-axis Python simulation.
LOCATION = "Cayey, Puerto Rico (modelo aproximado)"
LATITUDE = 18.1
PANEL_WIDTH, PANEL_HEIGHT = 1.00, 1.65
PANEL_AREA = PANEL_WIDTH * PANEL_HEIGHT
PANEL_EFFICIENCY = 0.20
PEAK_DNI = 850.0
DIFFUSE_IRRADIANCE = 65.0
START_HOUR, END_HOUR, DT = 6.0, 18.0, 0.05

st.set_page_config(page_title="Solar Tracking PV", page_icon="☀️", layout="wide")
st.title("☀️ Solar Tracking Photovoltaic System")
st.caption(f"Simulación educativa interactiva de un seguidor solar de dos ejes — {LOCATION}")
st.info("Modelo aproximado para fines educativos. La irradiancia y la trayectoria solar son supuestos simplificados, no mediciones reales del lugar.")

def solar_position(hour):
    daylight = np.clip((hour - START_HOUR) / (END_HOUR - START_HOUR), 0, 1)
    elevation = 75.0 * np.sin(np.pi * daylight)
    azimuth = 90.0 + 180.0 * daylight
    return max(0.0, float(elevation)), float(azimuth)

def sun_vector(elevation_deg, azimuth_deg):
    el, az = np.radians(elevation_deg), np.radians(azimuth_deg)
    return np.array([np.cos(el)*np.sin(az), np.cos(el)*np.cos(az), np.sin(el)])

def rotation_matrix(azimuth_deg, panel_tilt_deg):
    az, tilt = np.radians(azimuth_deg), np.radians(panel_tilt_deg)
    u = np.array([np.cos(az), -np.sin(az), 0.0])
    n = np.array([np.sin(tilt)*np.sin(az), np.sin(tilt)*np.cos(az), np.cos(tilt)])
    v = np.cross(n, u)
    v /= np.linalg.norm(v)
    return u, v, n

def irradiance_power(hour, panel_azimuth, panel_tilt):
    elevation, sun_az = solar_position(hour)
    if elevation <= 0:
        return 0.0, 0.0
    sun = sun_vector(elevation, sun_az)
    _, _, normal = rotation_matrix(panel_azimuth, panel_tilt)
    cos_incidence = max(0.0, float(np.dot(sun, normal)))
    dni = PEAK_DNI * (0.82 + 0.18*np.sin(np.radians(elevation)))
    diffuse = DIFFUSE_IRRADIANCE * (1 + np.cos(np.radians(panel_tilt))) / 2
    poa = dni*cos_incidence + diffuse
    return poa, poa*PANEL_AREA*PANEL_EFFICIENCY

def tracker_angles(hour):
    elevation, azimuth = solar_position(hour)
    return azimuth, 90.0-elevation

def panel_power_at(hour, azimuth, tilt):
    return irradiance_power(hour, azimuth, tilt)[1]

times = np.arange(START_HOUR, END_HOUR + DT, DT)
fixed_tilt, fixed_azimuth = LATITUDE, 180.0
fixed_powers = np.array([panel_power_at(t, fixed_azimuth, fixed_tilt) for t in times])
track_powers = np.array([panel_power_at(t, *tracker_angles(t)) for t in times])

def cumulative_energy(power):
    return np.concatenate(([0.0], np.cumsum((power[1:]+power[:-1])*0.5*np.diff(times))))

fixed_energy = cumulative_energy(fixed_powers)
track_energy = cumulative_energy(track_powers)
fixed_total, track_total = float(fixed_energy[-1]), float(track_energy[-1])
gain = (track_total/fixed_total-1)*100 if fixed_total > 0 else 0.0

def transform(points, center, u, v, n):
    return center[None,:] + points[:,0:1]*u[None,:] + points[:,1:2]*v[None,:] + points[:,2:3]*n[None,:]

def add_line(fig, a, b, color, width):
    fig.add_trace(go.Scatter3d(x=[a[0],b[0]], y=[a[1],b[1]], z=[a[2],b[2]],
                               mode="lines", line=dict(color=color,width=width), showlegend=False,
                               hoverinfo="skip"))

def build_3d(hour):
    elevation, sun_az = solar_position(hour)
    panel_az, panel_tilt = tracker_angles(hour)
    u,v,n = rotation_matrix(panel_az,panel_tilt)
    fig = go.Figure()
    # Base frame and pedestal
    base = [np.array([-0.42,-0.34,0.04]),np.array([0.42,-0.34,0.04]),
            np.array([0.42,0.34,0.04]),np.array([-0.42,0.34,0.04])]
    for i in range(4): add_line(fig,base[i],base[(i+1)%4],"#687681",7)
    pivot=np.array([0.0,0.0,1.35])
    add_line(fig,np.array([0,0,0.08]),pivot,"#687681",12)
    theta=np.linspace(0,2*np.pi,80)
    fig.add_trace(go.Scatter3d(x=0.27*np.cos(theta),y=0.27*np.sin(theta),z=np.full_like(theta,1.12),
                               mode="lines",line=dict(color="#aeb8c2",width=5),showlegend=False,hoverinfo="skip"))
    center=pivot+np.array([0,0,0.18])
    w,h=PANEL_WIDTH,PANEL_HEIGHT
    local_corners=np.array([[-w/2,-h/2,0],[w/2,-h/2,0],[w/2,h/2,0],[-w/2,h/2,0]])
    corners=transform(local_corners,center,u,v,n)
    # Panel backing
    fig.add_trace(go.Mesh3d(x=corners[:,0],y=corners[:,1],z=corners[:,2],
        i=[0,0],j=[1,2],k=[2,3],color="#263746",opacity=1,showscale=False,hoverinfo="skip"))
    # Photovoltaic cells, 6 rows x 4 columns
    cell_gap=0.018
    cell_w=(w-5*cell_gap)/4
    cell_h=(h-7*cell_gap)/6
    for r in range(6):
        for c in range(4):
            x0=-w/2+cell_gap+c*(cell_w+cell_gap)
            y0=-h/2+cell_gap+r*(cell_h+cell_gap)
            poly=np.array([[x0,y0,0.012],[x0+cell_w,y0,0.012],
                           [x0+cell_w,y0+cell_h,0.012],[x0,y0+cell_h,0.012]])
            q=transform(poly,center,u,v,n)
            fig.add_trace(go.Mesh3d(x=q[:,0],y=q[:,1],z=q[:,2],i=[0,0],j=[1,2],k=[2,3],
                color="#164b80",opacity=1,showscale=False,hoverinfo="skip"))
    frame=transform(local_corners+np.array([0,0,0.025]),center,u,v,n)
    for i in range(4): add_line(fig,frame[i],frame[(i+1)%4],"#c1cbd3",6)
    add_line(fig,center-0.55*u-0.10*n,center+0.55*u-0.10*n,"#626e78",6)
    add_line(fig,pivot,center-0.42*u-0.42*v-0.08*n,"#d18b35",4)
    add_line(fig,pivot,center+0.42*u-0.42*v-0.08*n,"#d18b35",4)
    sun=sun_vector(elevation,sun_az)
    sun_end=center+2.0*sun
    fig.add_trace(go.Scatter3d(x=[sun_end[0]],y=[sun_end[1]],z=[sun_end[2]],mode="markers",
        marker=dict(size=7,color="#ffb52e"),name="Sol"))
    fig.add_trace(go.Scatter3d(x=[center[0],sun_end[0]],y=[center[1],sun_end[1]],z=[center[2],sun_end[2]],
        mode="lines",line=dict(color="#f0a52b",width=5),showlegend=False,hoverinfo="skip"))
    fig.update_layout(height=600,margin=dict(l=0,r=0,t=35,b=0),title="Modelo CAD 3D — seguidor de dos ejes",
        scene=dict(xaxis_title="Este / Oeste (m)",yaxis_title="Norte / Sur (m)",zaxis_title="Altura (m)",
          xaxis=dict(range=[-2,2]),yaxis=dict(range=[-2,2]),zaxis=dict(range=[0,3.7]),
          aspectmode="manual",aspectratio=dict(x=1,y=1,z=0.9),camera=dict(eye=dict(x=1.6,y=-1.8,z=1.2))),
        showlegend=False)
    return fig

st.sidebar.header("Control de la simulación")
hour=st.sidebar.slider("Hora solar",min_value=6.0,max_value=18.0,value=12.0,step=0.1,format="%.1f h")
if st.sidebar.button("Reiniciar a las 6:00 a. m."):
    st.session_state["reset_hour"]=6.0
    st.rerun()
if "reset_hour" in st.session_state:
    # The slider's selected value remains user-controlled after rerun; use reset button to guide selection.
    st.sidebar.success("Selecciona 6.0 h en el control para comenzar desde el amanecer.")

elevation,sun_az=solar_position(hour)
panel_az,panel_tilt=tracker_angles(hour)
_,p_fixed=irradiance_power(hour,fixed_azimuth,fixed_tilt)
_,p_track=irradiance_power(hour,panel_az,panel_tilt)
idx=int(np.clip(np.searchsorted(times,hour),0,len(times)-1))
c1,c2,c3=st.columns(3)
c1.metric("Energía diaria — panel fijo",f"{fixed_total:,.1f} Wh")
c2.metric("Energía diaria — seguidor",f"{track_total:,.1f} Wh")
c3.metric("Ganancia estimada",f"{gain:+.1f}%")
left,right=st.columns([1.15,1])
with left:
    st.plotly_chart(build_3d(hour),use_container_width=True)
with right:
    st.subheader("Lecturas de la hora seleccionada")
    st.metric("Potencia DC — panel fijo",f"{p_fixed:.1f} W")
    st.metric("Potencia DC — seguidor",f"{p_track:.1f} W")
    st.write(f"**Elevación solar:** {elevation:.1f}°")
    st.write(f"**Azimut solar:** {sun_az:.1f}°")
    st.write(f"**Orientación del panel:** azimut {panel_az:.1f}°, inclinación {panel_tilt:.1f}°")
    st.caption("El panel se orienta idealmente hacia el Sol en este modelo.")

power_fig=go.Figure()
power_fig.add_trace(go.Scatter(x=times,y=fixed_powers,name="Panel fijo",line=dict(color="#54c8c2",width=3)))
power_fig.add_trace(go.Scatter(x=times,y=track_powers,name="Seguidor de dos ejes",line=dict(color="#f4b942",width=3)))
power_fig.add_vline(x=hour,line_dash="dash",line_color="gray")
power_fig.update_layout(title="Potencia DC estimada",xaxis_title="Hora solar",yaxis_title="Potencia (W)",height=350,margin=dict(l=10,r=10,t=45,b=10),legend=dict(orientation="h"))
st.plotly_chart(power_fig,use_container_width=True)

energy_fig=go.Figure()
energy_fig.add_trace(go.Scatter(x=times,y=fixed_energy,name="Panel fijo",line=dict(color="#54c8c2",width=3)))
energy_fig.add_trace(go.Scatter(x=times,y=track_energy,name="Seguidor de dos ejes",line=dict(color="#f4b942",width=3)))
energy_fig.add_vline(x=hour,line_dash="dash",line_color="gray")
energy_fig.update_layout(title="Energía acumulada estimada",xaxis_title="Hora solar",yaxis_title="Energía (Wh)",height=350,margin=dict(l=10,r=10,t=45,b=10),legend=dict(orientation="h"))
st.plotly_chart(energy_fig,use_container_width=True)

st.caption("Supuestos del modelo: panel de 1.00 × 1.65 m, eficiencia del 20 %, DNI máximo de 850 W/m² e irradiancia difusa de 65 W/m². La simulación no incluye sombras, nubosidad variable, pérdidas eléctricas ni consumo real de motores.")
