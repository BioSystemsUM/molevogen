##NEEDS TO BE UPDATED


FROM nvidia/cuda:11.0-devel-ubuntu18.04

RUN apt-get update --fix-missing && \
    apt-get install -y wget bzip2 ca-certificates curl git vim libxrender1 && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

RUN wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-py37_4.9.2-Linux-x86_64.sh -O /tmp/miniconda.sh \
    && bash /tmp/miniconda.sh -b -p /opt/conda \
    && rm /tmp/miniconda.sh \
    && ln -s /opt/conda/etc/profile.d/conda.sh /etc/profile.d/conda.sh \
    && echo ". /opt/conda/etc/profile.d/conda.sh" >> ~/.bashrc \
    && echo "conda activate base" >> ~/.bashrc

ENV PATH=/opt/conda/bin:$PATH

RUN conda install -y -c anaconda notebook==6.3.0

RUN conda install -c mjohnson541 rdkit 

#RUN conda install -y -c rdkit rdkit==2020.09.1.0 

RUN pip install tensorflow-gpu==2.4.1 keras==2.4.3 joblib pillow h5py deepchem==2.5.0

Run pip install inspyred==1.0.1 bunch==1.0.1 jmetalpy==1.5.5 torch==1.6.0 scikit-learn==0.24.1

RUN pip install selfies deepsmiles

ADD ./SA_Score /opt/conda/share/RDKit/Contrib/SA_Score/

ADD ./deepgen/ /deepgen/

ADD ./DeepMol/ /DeepMol/

RUN cd /DeepMol/ && \
    python setup.py install

RUN cd ../deepgen/deepmolgen/ && \
    python setup.py install

