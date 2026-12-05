# References check

"yes" means title, authors and ID were read from the source named in the ID column on 2026-11-29.
The author must re-open every link before submission.

| key | title | authors | year | ID / URL | verified | cite for |
|---|---|---|---|---|---|---|
| veeling2018rotation | Rotation Equivariant CNNs for Digital Pathology | Veeling, Linmans, Winkens, Cohen, Welling | 2018 | arXiv:1806.03962 | yes (arXiv API; also PCam README) | PCam dataset, P4M-DenseNet baseline (AUC 96.3, acc 89.8 per PCam README) |
| bejnordi2017camelyon | Diagnostic Assessment of Deep Learning Algorithms for Detection of Lymph Node Metastases in Women With Breast Cancer | Ehteshami Bejnordi et al. | 2017 | doi:10.1001/jama.2017.14585 | yes (Crossref) | Camelyon16 source slides |
| kaggle2019hcd | Histopathologic Cancer Detection | Kaggle | 2019 | kaggle.com/competitions/histopathologic-cancer-detection | yes (Kaggle CLI: deadline 2019-03-30, Playground) | competition, leaderboard metric |
| chen2019writeup | How I drop from 0.9805 Private LB to 0.974 (113rd Solution) | Hanke Chen | 2019 | Kaggle writeup URL | yes (page read in browser) | upscaling, CV-vs-LB lesson, white-centre post-processing failure |
| selvaraju2017gradcam | Grad-CAM | Selvaraju, Cogswell, Das, Vedantam, Parikh, Batra | 2016 | arXiv:1610.02391 | yes (arXiv API) | explanation method |
| zhou2016cam | Learning Deep Features for Discriminative Localization | Zhou, Khosla, Lapedriza, Oliva, Torralba | 2015 | arXiv:1512.04150 | yes (arXiv API, all 5 authors) | CAM |
| adebayo2018sanity | Sanity Checks for Saliency Maps | Adebayo, Gilmer, Muelly, Goodfellow, Hardt, Kim | 2018 | arXiv:1810.03292 | yes (arXiv API) | randomisation check |
| liu2022convnext | A ConvNet for the 2020s | Liu, Mao, Wu, Feichtenhofer, Darrell, Xie | 2022 | arXiv:2201.03545 | yes (arXiv API) | main backbone |
| tan2019efficientnet | EfficientNet | Tan, Le | 2019 | arXiv:1905.11946 | yes (arXiv API) | second backbone |
| he2016resnet | Deep Residual Learning for Image Recognition | He, Zhang, Ren, Sun | 2015 | arXiv:1512.03385 | yes (arXiv API) | related backbones |
| huang2017densenet | Densely Connected Convolutional Networks | Huang, Liu, van der Maaten, Weinberger | 2016 | arXiv:1608.06993 | yes (arXiv API) | baseline family |
| deng2009imagenet | ImageNet: A large-scale hierarchical image database | Deng, Dong, Socher, Li, Li, Fei-Fei | 2009 | doi:10.1109/CVPR.2009.5206848 | yes (Crossref) | pretraining |
| tellez2019quantifying | Quantifying the effects of data augmentation and stain color normalization ... | Tellez, Litjens, Bandi, Bulten, Bokhorst, Ciompi, van der Laak | 2019 | arXiv:1902.06543 | yes (arXiv API, all 7 authors) | HED augmentation |
| ruifrok2001quantification | Quantification of histochemical staining by color deconvolution | Ruifrok, Johnston | 2001 | PMID 11531144, Anal Quant Cytol Histol 23(4):291-9 | yes (PubMed) | stain basis |
| loshchilov2019adamw | Decoupled Weight Decay Regularization | Loshchilov, Hutter | 2017 | arXiv:1711.05101 | yes (arXiv API) | optimiser |
| loshchilov2017sgdr | SGDR | Loshchilov, Hutter | 2016 | arXiv:1608.03983 | yes (arXiv API) | cosine schedule |
| tarvainen2017mean | Mean teachers are better role models | Tarvainen, Valpola | 2017 | arXiv:1703.01780 | yes (arXiv API) | EMA of weights |
| izmailov2018swa | Averaging Weights Leads to Wider Optima ... | Izmailov, Podoprikhin, Garipov, Vetrov, Wilson | 2018 | arXiv:1803.05407 | yes (arXiv API) | weight averaging |
| paszke2019pytorch | PyTorch | Paszke et al. | 2019 | arXiv:1912.01703 | yes (arXiv API) | software |
| wightman2019timm | PyTorch Image Models | Wightman | 2019 | github.com/huggingface/pytorch-image-models, concept DOI 10.5281/zenodo.4414861 | yes (Zenodo API) | software, pretrained weights |
| liu2017gigapixel | Detecting Cancer Metastases on Gigapixel Pathology Images | Liu, Gadepalli, Norouzi, Dahl, ... | 2017 | arXiv:1703.02442 | yes (arXiv API) | Camelyon16 patch classifiers |
| chen2024uni | A General-Purpose Self-Supervised Model for Computational Pathology | Chen, Ding, Lu, Williamson, ... | 2023 | arXiv:2308.15474 | yes (arXiv API) | pathology foundation models (no numbers quoted) |

## Added 2026-12-05 (simulated review, docs/review/)

| key | title | authors | year | identifier | verified | used for |
|---|---|---|---|---|---|---|
| zeiler2014visualizing | Visualizing and Understanding Convolutional Networks | Zeiler, Fergus | 2014 | doi:10.1007/978-3-319-10590-1_53, arXiv:1311.2901 | yes (Crossref, arXiv API) | occlusion sensitivity |
| samek2017evaluating | Evaluating the Visualization of What a Deep Neural Network Has Learned | Samek, Binder, Montavon, Lapuschkin, Muller | 2017 | doi:10.1109/TNNLS.2016.2599820 | yes (Crossref) | region perturbation |
| petsiuk2018rise | RISE | Petsiuk, Das, Saenko | 2018 | arXiv:1806.07421 | yes (arXiv API) | deletion/insertion |
| hooker2019benchmark | A Benchmark for Interpretability Methods in Deep Neural Networks | Hooker, Erhan, Kindermans, Kim | 2019 | arXiv:1806.10758 (comment: NeurIPS 2019) | yes (arXiv API) | ROAR, masking shift |
| rong2022road | A Consistent and Efficient Evaluation Strategy for Attribution Methods | Rong, Leemann, Borisov, Kasneci, Kasneci | 2022 | arXiv:2202.00449 (comment: ICML 2022) | yes (arXiv API) | ROAD, fill leakage |
| jacovi2020faithfulness | Towards Faithfully Interpretable NLP Systems | Jacovi, Goldberg | 2020 | doi:10.18653/v1/2020.acl-main.386 | yes (Crossref) | plausibility vs faithfulness |
| geirhos2020shortcut | Shortcut learning in deep neural networks | Geirhos et al. (7) | 2020 | doi:10.1038/s42256-020-00257-z | yes (Crossref, arXiv API) | shortcut framing |
| litjens2018camelyon | 1399 H&E-stained sentinel lymph node sections ...: the CAMELYON dataset | Litjens et al. | 2018 | doi:10.1093/gigascience/giy065 | yes (Crossref) | Camelyon data source |

Correction: the Camelyon16 JAMA abstract (PubMed 29234806) gives 270 training and 129 test whole-slide images (399), and says the best algorithm beat 11 pathologists working with a time constraint; the text was changed to match.
