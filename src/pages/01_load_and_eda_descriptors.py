import streamlit as st
import data_processing as dp
import graphs
import numpy as np
st.markdown(
    """
    <style>
    .block-container {
        max-width: 1000px;
        ;/* Ajusta el valor a tu gusto */
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title('Data analysis in experiment tracking')
st.sidebar.header('EDA settings')
datapath = st.file_uploader('Upload dataset', type=['csv'])


    
for key in ['header', 'tail', 'resume', 'rows', 'cols', 'dtypes', 'mean', 'median', 'mode', 'data']:
    st.session_state.setdefault(key, None)
    
if datapath is not None:
        
        
        st.session_state['data'] = dp.load(datapath)
        st.write('Data uploaded succesfully')
        
        if st.session_state['data'] is not None:
            with st.expander("📂 Dataset Preview", expanded=False):
                st.write("**Data header**")
                st.write(st.session_state['data'].head())
                st.write("**Data tail**")
                st.write(st.session_state['data'].tail())
            
            st.session_state['header'] = st.session_state['data'].head()
            st.session_state['tail'] = st.session_state['data'].tail()
            
        else:
            dp.warning_no_data()
        box_menu = st.sidebar.selectbox('Stadistics', ['General stats descriptions',
                                                         'Central tendency measures',
                                                         'Dispersion measures',
                                                         'Graphics'])
        
        
        if box_menu == 'General stats descriptions':
            st.subheader('General statistics descriptions')
            if st.session_state['data'] is not None:
                
                resume, shape, dtypes = dp.eda_descriptor(st.session_state['data'])   
                st.write(resume)
                st.write('**Dimensions**')
                st.write(f'{shape[0]} rows, {shape[1]} columns')
                st.subheader('Data types')
                st.write(dtypes)
                st.session_state['resume'] = resume
                st.session_state['rows'] = shape[0]
                st.session_state['cols'] = shape[1]
                st.session_state['dtypes'] = dtypes
            else:
                dp.warning_no_data() 
                  
        if box_menu == 'Central tendency measures':
            st.subheader('Central tendency measures')
            if st.session_state['data'] is not None:
                
                mean, median, mode = dp.measures_central_trend(st.session_state['data'])
                st.subheader('Mean')
                st.write(mean)
                st.subheader('Median')
                st.write(median)
                st.subheader('Mode')
                st.write(mode)
                st.session_state['mean'] = mean
                st.session_state['median'] = median
                st.session_state['mode'] = mode
            else:
                dp.warning_no_data()
        
        if box_menu == 'Dispersion measures':
            st.subheader('Dispersion measures')
            if st.session_state['data'] is not None:
                
                cuantile_selected = st.sidebar.slider('Cuantile', 0.0, 1.0, 0.5)
                std, range, cuantile = dp.dispersion_measures(st.session_state['data'], cuantile_selected)
                st.subheader('Standard desviation')
                st.write(std)
                st.subheader('Range')
                st.write(range)
                st.subheader('Cuantile')
                st.write(cuantile)
                st.session_state['std'] = std
                st.session_state['range'] = range
                st.session_state['cuantile'] = cuantile
                st.session_state['cuantile_selected'] = cuantile_selected
            else:
                dp.warning_no_data()
        
        if box_menu == 'Graphics':
            st.subheader('Data visualization')
            st.session_state['bin_slider'] = st.sidebar.slider('Number of bins for the histogram',
                                                               min_value=1,
                                                               max_value=100,
                                                               value=10)
            numeric_cols = st.session_state['data'].select_dtypes(include=np.number).columns
            st.session_state['label_data_selection'] = st.sidebar.selectbox('Select a dataset label', options=numeric_cols)
            
            graphs.hist_plot(st.session_state['data'][st.session_state['label_data_selection']], st.session_state['bin_slider'])
            
            st.session_state['alpha_scatter_plot'] = st.sidebar.slider('Alpha graphic values - scatter plot',
                                                                       min_value=0.0,
                                                                       max_value=1.0,
                                                                       value=0.6)
            st.session_state['multiselect_scatter_plot'] = st.sidebar.multiselect('Scatter plot. Choose 2 different labels',
                                                                                  options=numeric_cols,
                                                                                  max_selections=2)
            
            if len(st.session_state['multiselect_scatter_plot']) == 2:
                correlation = st.session_state['data'][st.session_state['multiselect_scatter_plot']].corr().iloc[0, 1]
                st.write(f"📈 **Pearson correlation between {st.session_state['multiselect_scatter_plot'][0]} and {st.session_state['multiselect_scatter_plot'][1]}: {correlation:.2f}**")
                graphs.scatter_plot(x=st.session_state['data'][st.session_state['multiselect_scatter_plot'][0]],
                                y=st.session_state['data'][st.session_state['multiselect_scatter_plot'][1]],
                                alpha=st.session_state['alpha_scatter_plot'],
                                label_x=st.session_state['multiselect_scatter_plot'][0],
                                label_y=st.session_state['multiselect_scatter_plot'][1])
        
            
            st.session_state['multiselect_heatmap_corr_features'] = st.sidebar.multiselect('Heatmap correlation features',
                                                                                           options=numeric_cols)
                                                                                                                    
            
            
            if len(st.session_state['multiselect_heatmap_corr_features'])>=2:                                                                            
                graphs.heatmap_plot(st.session_state['data'].loc[:, st.session_state['multiselect_heatmap_corr_features']])
                