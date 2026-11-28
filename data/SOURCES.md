# Data sources

| Input (place under `data/raw/`) | Source | Licence / terms |
| --- | --- | --- |
| `dsa/human/human_T1w.nii.gz`, `human_T2w.nii.gz` | ICBM 2009b nonlinear symmetric template, via github.com/frankyeh/DSI-Studio-atlas | © 1993–2009 Louis Collins, McConnell Brain Imaging Centre, MNI, McGill University; permissive, keep copyright notice |
| `dsa/human/CerebrA.nii.gz` | CerebrA (Manera et al., 2020, Sci Data), same repository | Open; cite the paper |
| `dsa/human/THOMAS.nii.gz` | THOMAS thalamic nuclei (Su et al., 2019) | CC0 |
| `dsa/human/ATAG_basal_ganglia.nii.gz` | ATAG (Keuken et al., 2014) | Licence not confirmed — check before public release |
| `dsa/human/Cerebellum-SUIT.nii.gz` | SUIT (Diedrichsen et al., 2009) | CC BY-NC 3.0 (non-commercial) |
| `dsa/human/FreeSurferSeg.nii.gz` | FreeSurfer segmentation of the template, same repository | Used only for a brain mask |
| `tract/human.tt.gz`, `tract/human.txt` | HCP-1065 population tractography atlas (Yeh, 2022, Nat Commun), github.com/data-others/tract | CC BY-SA 4.0. Acknowledge: Data were provided in part by the Human Connectome Project, WU-Minn Consortium (PIs David Van Essen and Kamil Ugurbil; 1U54MH091657) |
| `HQA_Cerebrovasculature/...` (Subject0001 T1, TOF-MRA, vessel annotation) | github.com/YingChen7/HQA_Cerebrovasculature | Repository is Apache-2.0; original image source not stated — check before public release |
| `Acute-stroke_Detection_Segmentation/data/template/ArterialAtlas_padding.nii.gz` | Arterial territory atlas (Liu et al., 2023), github.com/Chin-Fu-Liu/Acute-stroke_Detection_Segmentation | CC BY-SA 4.0; used only to group vessel branches |
| `bodyparts3d/stl/FMA*.stl` (vertebrae, sacrum, ribs, discs; back, neck, psoas and abdominal-wall muscles; great vessels; viscera; skin) | BodyParts3D, The Database Center for Life Science (Mitsuhashi et al., Nucleic Acids Res 2009), STL conversion at github.com/Kevin-Mattheus-Moerman/BodyParts3D (`assets/BodyParts3D_data/stl/`) | CC BY-SA 2.1 JP. Attribute: "BodyParts3D, © The Database Center for Life Science licensed under CC Attribution-Share Alike 2.1 Japan". Derived meshes (`spine-data.wasm`, `spine-soft.wasm`) are share-alike |
| `pam50/template/`, `pam50/atlas/` (T2 template, cord/CSF/grey-matter masks, white-matter tract atlas, level labels) | PAM50 spinal cord template and atlas (De Leener et al., NeuroImage 2018;165:170–9), github.com/spinalcordtoolbox/PAM50 | No licence file in the repository — check before public release; cite the paper |
| `wholespine/ws/` (3D T2w 1 mm of 56 adults, with TotalSpineSeg vertebra/disc labels and canal, cord and CSF masks; cropped 12 mm above the highest vertebra) | OpenNeuro ds005616 "Whole-Spine" v1.1.6 (Molinier N, Bédard S, Boudreau M, Callot V, Pageot C, Laines-Medina N, Alonso-Ortiz E, Valošek J, Cohen-Adad J; doi:10.18112/openneuro.ds005616.v1.1.6). Mirrored, cropped below the skull, as release asset github.com/DIC-source/Corridor_atlas/releases/tag/wholespine_v1 (T2) and wholespine_t1_v1 (`wholespine/t1/`: 3D T1w MPRAGE of 58 adults with the same labels, cropped to the body box) | CC0 |
| `mouches/tofAverage.nii`, `vesselProbabilities.nii`, `vesselRadius.nii` | Background MRA (population average) and the vessel probability map that the named artery centerlines are traced on. Mouches P, Forkert ND. A statistical atlas of cerebral arteries generated using multi-center MRA datasets from healthy subjects. Sci Data 2019;6:29 (Calgary MIPLab). Mirrored as release assets: github.com/DIC-source/Corridor_atlas/releases/tag/mri_data_v1 | Check the licence on the original figshare record; cite the paper |

The single-subject HQA example MRA is no longer used in the packed data (replaced by the population atlases).

## Reference only (not used in the packed data)

| Input | Source | Licence / terms |
| --- | --- | --- |
| `topbrain/topcow_{mr,ct}_{005..010}*.nii` + label maps | **Reference only, not used in the build.** TopBrain challenge data release v3 (Zenodo 10.5281/zenodo.16623495), mirrored at github.com/DIC-source/Corridor_atlas/releases/tag/topbrain_v1 | Open use, attribution required; commercial use requires the data owner's permission. Cite Yang et al., medRxiv 2026 (TopBrain) and NEJM AI 2026 (TopCoW) |
