---
title: Dimensionality Reduction and Land Cover Classification with NEON Hyperspectral and Canopy Height Model Data
description: Learn how to reduce NEON's 426-band airborne hyperspectral reflectance data to a compact set of principal components using memory-efficient representative sampling, then combine those components with a lidar-derived Canopy Height Model to classify land cover with a Random Forest classifier.
author: NEONScience
tags: hyperspectral, neon, pca, classification
date_published: 2026-04-17
---
<!--
Copyright 2023 The Google Earth Engine Community Authors

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

[Open Lesson Repository In Code Editor](https://code.earthengine.google.com/?accept_repo=users/neon-aop-gee/aop-pca)

## Background

The National Ecological Observatory Network (NEON), funded by the U.S. National Science Foundation, provides 1 meter resolution [airborne datasets](https://developers.google.com/earth-engine/datasets/publisher/neon-prod-earthengine) across the United States, including 426 band [hyperspectral data](https://developers.google.com/earth-engine/datasets/catalog/projects_neon-prod-earthengine_assets_HSI_REFL_002) and lidar-derived [Canopy Height Model](https://developers.google.com/earth-engine/datasets/catalog/projects_neon-prod-earthengine_assets_CHM_001) data. Click to learn more about [NEON](https://www.neonscience.org/) and NEON's [Airborne Remote Sensing](https://www.neonscience.org/data-collection/airborne-remote-sensing) program, which provide high-resolution open datasets ideal for pairing with satellite data.

## Overview

The principal components transform is a spectral rotation that takes spectrally correlated image data and outputs uncorrelated bands. In this tutorial, you will apply Principal Component Analysis (PCA) to reduce the National Ecological Observatory Network's (NEON's) 426-band airborne reflectance data to a compact set of uncorrelated components. You will then use those components alongside a lidar-derived Canopy Height Model (CHM) to classify land cover with both k-Means unsupervised clustering and a Random Forest supervised classifier, and compare the classifications provided by each approach.

This tutorial will cover:

1. Reading in the NEON Hyperspectral dataset, assess weather quality and select the AOI
2. Computing Principal Component Analysis on reflectance data using representative sampling
3. Running k-Means unsupervised classification with z-scored feature stack
4. Running a random forest supervised classification with the same feature stack
5. Discussion - comparing the classification methods

## 1. Read in the NEON Hyperspectral Image Collection and select the Area of Interest

[Part 1 - Open In Code Editor](https://code.earthengine.google.com/7350392076e1044dab84a1af45355e58)

Retrieve the [NEON Surface Bidirectional Reflectance](https://developers.google.com/earth-engine/datasets/catalog/projects_neon-prod-earthengine_assets_HSI_REFL_002) as an `ee.ImageCollection` and select the site and date. This tutorial will focus on the [Smithsonian Environmental Research Center NEON / SERC](https://www.neonscience.org/field-sites/serc) site in Maryland as an example. NEON airborne data are typically collected at 1000 m Above Ground Level (AGL), and flights are targeted during cloud-free conditions, if possible. Unlike satellite data, the aircraft is collecting below the clouds, which means cloud filtering is not an option. Instead, NEON reflectance data include a Weather Quality Indicator (WQI) band, which indicates percent cloud cover, as recorded by flight operators collecting the data. NEON recommends using < 10% cloud cover data, when possible. In the first script, we'll map the cloud cover conditions for the SERC 2022 collection and select an area that was collected in the best weather conditions that encompasses a variety of land cover types. This AOI will be used in the rest of the lesson.

```js
// ------------------------------------------------------------
// Load NEON bidirectional reflectance, inspect weather QA,
// and define the area of interest in a cloud-free area.
// ------------------------------------------------------------

// Display all available images for the NEON bidirectional reflectance image collection
// at the Smithsonian Environmental Research Center (SERC) site.
// https://www.neonscience.org/field-sites/serc
// Find info about all of NEON's sites here: https://www.neonscience.org/field-sites
var reflCol = ee.ImageCollection('projects/neon-prod-earthengine/assets/HSI_REFL/002')
  .filterMetadata('NEON_SITE', 'equals', 'SERC');

// Display available images in the HSI_REFL/002 Image Collection at SERC
print('NEON Bidirectional Reflectance Images at the SERC site:');
print(reflCol.aggregate_array('system:index'));

// Load SERC reflectance data for 2022
var reflImage = reflCol
  .filterDate('2022-01-01', '2022-12-31')
  .filterMetadata('NEON_SITE', 'equals', 'SERC')
  .first();

print('Reflectance image', reflImage);

// Select QA bands and the weather quality layer
var qaBands = reflImage.select('[^B].*');
var weatherQa = reflImage.select('Weather_Quality_Indicator');

print('QA bands', qaBands);
print('Weather QA values: 1 = <10% cloud cover, 2 = 10-50%, 3 = >50%');

// Keep only clear-weather pixels
var clearMask = weatherQa.eq(1);
var clearRefl = reflImage.updateMask(clearMask);

// Display layers
Map.centerObject(reflImage, 12);

// Weather QA map (Green=<10% clouds, Yellow = 10-50% clouds, Red = >50% clouds)
Map.addLayer(
  weatherQa,
  {min: 1, max: 3, palette: ['green', 'yellow', 'red'], opacity: 0.3},
  'Weather QA',
  0 // don't display this layer, by default (can toggle in the layers menu)
);

// Reflectance RGB (<10% cloud cover only)
Map.addLayer(clearRefl, {bands: ['B053', 'B035', 'B019'], min: 103, max: 1160}, 'Reflectance RGB');

// Define area of interest
// Select area within the <10% cloud cover that encompasses some different land cover types
var aoi = ee.Geometry.Rectangle([-76.5413, 38.8624, -76.5183, 38.8968]);

Map.addLayer(aoi, {color: 'white', opacity: 0.25}, 'AOI');
// Map.addLayer(rgbImage.clip(aoi), {min: 103, max: 1160}, 'AOI RGB');

// display the citation information (included as a property)
var reflProperties = reflImage.toDictionary();

// data citation - see https://www.neonscience.org/data/guidelines-policies/citing
var reflCitation = reflProperties.select(['CITATION']);
print('Data Citation:', reflCitation);
```

![SERC 2022 WQI](serc-wqi-map.png)
**Figure 1:** Weather Quality Indicator Map of the 2022 collection over NEON's [SERC](https://www.neonscience.org/field-sites/serc) site, where green represents <10% cloud cover and yellow represents 10-50% cloud cover.

![SERC reflectance data with AOI](serc-refl-aoi.png)
**Figure 2:** True color image from the reflectance data, showing the Area of Interest (`aoi`) that will be used throughout the rest of the tutorial.

## 2. Compute Principal Component Analysis on reflectance data using representative sampling

[Part 2 - Open In Code Editor](https://code.earthengine.google.com/e58c50baf9d773764c9175acaaba3517)

With 426 spectral bands, computing PCA statistics across every pixel in the AOI would be memory-intensive in Earth Engine. Instead, this script draws a small representative sample of pixels (2,000 points at 1 m resolution) and uses that sample to estimate the band means and covariance matrix. The `geometry()` of the sampled `FeatureCollection` is a MultiPoint — so when passed to `reduceRegion`, statistics are computed only at those 2,000 pixel locations. The resulting 426 × 426 covariance matrix is estimated from that sample, which keeps memory and compute time manageable.

The `calcImagePca` function carries out four steps:
1. Convert the multi-band image to an array image for matrix algebra.
2. Subtract per-band means (computed over the sample) to center the data.
3. Compute the covariance matrix of the centered array over the sample geometry.
4. Compute eigenvalues and eigenvectors, then project the full image onto the eigenvectors to produce the PC bands.

Note that the statistics (steps 2–3) are estimated from the sample, but the projection (step 4) is applied to every pixel in the clipped AOI image, so the output PCA image covers the full AOI at full 1 m resolution.

```js
// ------------------------------------------------------------
// Compute principal components from NEON hyperspectral
// imagery over the AOI, and display a representative sample of
// pixels used to guide the PCA calculation.
// ------------------------------------------------------------

// Define area of interest
var aoi = ee.Geometry.Rectangle([-76.5413, 38.8624, -76.5183, 38.8968]);

// Analysis settings.
var analysisScale = 1;
var statsScale = 1;
// Sample count should be at least several times larger than band count (426).
var numberOfSamples = 2000;
var numComponents = 5;

// Load NEON reflectance for SERC in 2022 and clip to the AOI.
var reflImage = ee.ImageCollection('projects/neon-prod-earthengine/assets/HSI_REFL/002')
  .filterMetadata('NEON_SITE', 'equals', 'SERC')
  .filterDate('2022-01-01', '2022-12-31')
  .first()
  .select('B.*')
  .clip(aoi);

// Create a natural-color RGB composite for visualization.
// B053 ≈ red, B035 ≈ green, B019 ≈ blue.
var reflRgb = reflImage.select(['B053', 'B035', 'B019']);

// Display the AOI and RGB image.
Map.centerObject(aoi, 13);
Map.addLayer(reflRgb, {min: 103, max: 1160}, 'Reflectance RGB');
// Map.addLayer(aoi, {color: 'white'}, 'AOI', false);

// ------------------------------------------------------------
// Draw a representative sample of pixels
// ------------------------------------------------------------

// Sample a subset of pixels across the AOI. These points are used
// as a representative sample of the scene and can be displayed in
// the lesson to show where PCA statistics are being drawn from.
var samplePoints = reflImage.sample({
  region: aoi,
  scale: analysisScale,
  numPixels: numberOfSamples,
  seed: 1,
  geometries: true
});

// Add sample points as a map layer for the lesson figure.
Map.addLayer(
  samplePoints,
  {color: 'white'},
  'Representative sample points',
  false
);

print('Sample points', samplePoints.limit(10));
```

![PCA Representative Samples](pca-samples.png)
**Figure 3:** Representative sample points

The white points show where spectral statistics will be drawn from. A well-distributed sample like this, spread across forest, open water and man-made surfaces, helps the covariance matrix capture the full range of spectral variability in the scene, which in turn produces more representative eigenvectors. Next we'll define some functions to compute the PCA.

```javascript
// ------------------------------------------------------------
// Helper to generate PC band names: PC1, PC2, PC3, ...
// ------------------------------------------------------------
function getNewBandNames(prefix, num) {
  return ee.List.sequence(1, num).map(function(i) {
    return ee.String(prefix).cat(ee.Number(i).int().format());
  });
}

// ------------------------------------------------------------
// Function to perform Principal Component Analysis
// ------------------------------------------------------------

// This function:
// 1. computes the mean reflectance for each band
// 2. centers the image by subtracting the band means
// 3. computes the covariance matrix
// 4. projects the image into PCA space
function calcImagePca(image, numComponents, samplePoints, scale) {
  var bandNames = image.bandNames();
  var region = samplePoints.geometry();

  // Convert the image into an array for matrix operations.
  var arrayImage = image.toArray();

  // Compute the mean value of each band.
  var meanDict = image.reduceRegion({
    reducer: ee.Reducer.mean(),
    geometry: region,
    scale: scale,
    maxPixels: 1e13,
    bestEffort: true,
    tileScale: 16
  });

  // Convert band means into an image and center the data.
  var meanImage = ee.Image.constant(meanDict.values(bandNames)).rename(bandNames);
  var meanArray = meanImage.toArray().arrayRepeat(0, 1);
  var meanCentered = arrayImage.subtract(meanArray);

  // Compute the covariance matrix from the centered image.
  var covar = meanCentered.reduceRegion({
    reducer: ee.Reducer.centeredCovariance(),
    geometry: region,
    scale: scale,
    maxPixels: 1e13,
    bestEffort: true,
    tileScale: 16
  });

  // Compute eigenvalues and eigenvectors.
  var covarArray = ee.Array(covar.get('array'));
  var eigens = covarArray.eigen();
  var eigenValues = eigens.slice(1, 0, 1).project([0]);
  var eigenVectors = eigens.slice(1, 1);

  // Project the centered image onto the eigenvectors.
  var principalComponents = ee.Image(eigenVectors)
    .matrixMultiply(meanCentered.toArray(1));

  // Return the first n principal components.
  var pcaImage = principalComponents
    .arrayProject([0])
    .arraySlice(0, 0, numComponents)
    .arrayFlatten([getNewBandNames('PC', numComponents)]);

  return {pcaImage: pcaImage, eigenValues: eigenValues};
}

// ------------------------------------------------------------
// Apply PCA
// ------------------------------------------------------------
var pcaResult = calcImagePca(
  reflImage,
  numComponents,
  samplePoints,
  statsScale
);
var pcaImage = pcaResult.pcaImage;
var eigenValues = pcaResult.eigenValues;

print('PCA image', pcaImage);

// Print variance explained by each of the top PCs.
// Eigenvalues from the covariance matrix give the variance each PC captures.
var totalVariance = eigenValues.reduce(ee.Reducer.sum(), [0]).get([0]);
var pctEach = eigenValues.slice(0, 0, numComponents)
  .divide(totalVariance).multiply(100);
var pctCumulative = eigenValues.slice(0, 0, numComponents)
  .accum(0).divide(totalVariance).multiply(100);

print('Variance explained by top PCs', ee.Dictionary({
  pctEach: pctEach,
  pctCumulative: pctCumulative
}));

// ------------------------------------------------------------
// Export (uncomment to export, after changing the cloud project)
// NOTE: You will need to replace <your-cloud-project> with your own
// Google Cloud project ID wherever it appears throughout this tutorial.
// ------------------------------------------------------------
// Export.image.toAsset({
//   image: pcaImage,
//   description: '2022_SERC_6_PCA',
//   assetId: 'projects/<your-cloud-project>/assets/2022_SERC_6_PC5',
//   region: aoi,
//   scale: 1,
//   maxPixels: 1e13
// });
```

The variance output lets you confirm how much spectral information the top PCs retain. For this AOI, you should see something close to the following:

```
pctEach:       [87.4, 9.0, 1.5, 0.65, 0.45]
pctCumulative: [87.4, 96.4, 97.9, 98.6, 99.0]
```

PC1 alone captures roughly 87% of the total variance, reflecting the dominant spectral variation across vegetation, soil, and man-made surfaces in the scene. PC2 adds another ~9%, and by PC5, the cumulative variance is already around 99%, which means five principal components preserve nearly all the spectral structure of the original 426 bands. The remaining bands contribute mostly sensor noise and correlated atmospheric effects. This steep drop-off is typical of hyperspectral data, where adjacent bands are highly correlated, and is exactly why PCA is an effective dimensionality-reduction step before classification.

**Note:** Part 3 loads the PCA image as an asset rather than recomputing it. Before moving on, uncomment the `Export.image.toAsset` block at the end of the Part 2 script, replace `<your-cloud-project>` with your own Google Cloud project ID, run the script, and start the export from the **Tasks** tab. Wait for the export to finish before running Part 3.

## 3. k-Means Unsupervised Classification

[Part 3 - Open In Code Editor](https://code.earthengine.google.com/9443eba1585bbe651a4e5ee429746457)

k-Means is an unsupervised clustering algorithm that groups pixels purely by spectral and structural similarity, with no human-provided class labels. This makes it a useful first-pass classification tool: you can run it immediately after PCA without any training data, and the resulting clusters often correspond to land cover types that can then be interpreted visually.

The workflow here uses a z-scored PCA + CHM feature stack. Z-scoring is important for k-Means because the algorithm measures distance in feature space. Without the z-score, a band with a large numeric range (like raw reflectance values in the thousands) would dominate the clustering and suppress the contribution of narrower-range bands like the CHM. After clustering into 8 groups, each cluster's mean reflectance (from the RGB bands) and mean CHM height are computed to help you assign semantic land cover labels by visually comparing with the RGB reflectance image and CHM layers.

As a quick QA step, the script also generates a per-pixel confidence score to flag pixels that sit near cluster boundaries and may be ambiguously assigned.

**Note:** This script requires the PCA asset exported at the end of Part 2. Replace `<your-cloud-project>` in the `pcImage` asset path with your own Google Cloud project ID. Part 4 in turn loads the z-scored feature stack (`zStack`) as an asset, so also uncomment the `Export.image.toAsset` block in section 3a, update the project ID, and run the export from the **Tasks** tab before moving on to Part 4.

### 3a. Create z-scored feature stack and run k-Means

```js
// ------------------------------------------------------------
// Bandwise z-scoring of PC bands + CHM
// ------------------------------------------------------------

// Define area of interest.
var aoi = ee.Geometry.Rectangle([-76.5413, 38.8624, -76.5183, 38.8968]);

// Working scale in meters
var scale = 1;

// ------------------------------------------------------------
// Input data
// ------------------------------------------------------------

// Hyperspectral reflectance image for visual interpretation.
var reflImage = ee.Image(
  'projects/neon-prod-earthengine/assets/HSI_REFL/002/2022_SERC_6'
);

// CHM image from the same airborne campaign.
var chmImage = ee.Image(
  'projects/neon-prod-earthengine/assets/CHM/001/2022_SERC_6'
).rename('CHM');

// Principal components image from hyperspectral data.
// Update this for the cloud project where you saved your PCA
var pcImage = ee.Image(
  'projects/<your-cloud-project>/assets/2022_SERC_6_PC5'
);

// Inspect available PC band names if needed.
print('PC image band names', pcImage.bandNames());
print('CHM band names', chmImage.bandNames());

// ------------------------------------------------------------
// Select PC bands to include in the feature stack
// ------------------------------------------------------------

// Update these if your asset uses different band names.
var pcBands = ['PC1', 'PC2', 'PC3', 'PC4', 'PC5'];

// Build the feature stack: PCs + CHM
var featureStack = pcImage.select(pcBands).addBands(chmImage);

print('Feature stack', featureStack);

// ------------------------------------------------------------
// Function for per-band z-scoring
// ------------------------------------------------------------

function zScoreByBand(image, region, scale) {
  var stats = image.reduceRegion({
    reducer: ee.Reducer.mean().combine({
      reducer2: ee.Reducer.stdDev(),
      sharedInputs: true
    }),
    geometry: region,
    scale: scale,
    maxPixels: 1e13,
    bestEffort: true
  });

  var bandNames = image.bandNames();

  var meanImage = ee.Image.constant(
    bandNames.map(function(b) {
      return ee.Number(stats.get(ee.String(b).cat('_mean')));
    })
  ).rename(bandNames);

  var stdDevImage = ee.Image.constant(
    bandNames.map(function(b) {
      return ee.Number(stats.get(ee.String(b).cat('_stdDev')));
    })
  ).rename(bandNames);

  // Prevent divide-by-zero for bands with no variation.
  stdDevImage = stdDevImage.where(stdDevImage.eq(0), 1);

  return image.subtract(meanImage).divide(stdDevImage);
}

// Apply z-scoring bandwise across the stack.
var zStack = zScoreByBand(featureStack, aoi, scale);

// Optional: rename output bands to make the result explicit.
var zBandNames = featureStack.bandNames().map(function(b) {
  return ee.String(b).cat('_z');
});
zStack = zStack.rename(zBandNames);

print('Z-scored feature stack', zStack);

// ------------------------------------------------------------
// Uncomment to export the z-scored feature stack as an asset so it
// can be loaded directly in subsequent scripts without recomputing.
// ------------------------------------------------------------
// Export.image.toAsset({
//   image: zStack,
//   description: 'zStack_SERC_2022',
//   assetId: 'projects/<your-cloud-project>/assets/zStack_SERC_2022',
//   region: aoi,
//   scale: 1,
//   maxPixels: 1e13
// });

// ------------------------------------------------------------
// Quick visualization examples
// ------------------------------------------------------------

// Center map on AOI.
Map.centerObject(aoi, 13);

// Raw CHM
Map.addLayer(
  chmImage.clip(aoi),
  {min: 0, max: 30},
  'Raw CHM'
);

// Reflectance RGB
Map.addLayer(
  reflImage.clip(aoi),
  {bands: ['B053', 'B035', 'B019'], min: 0, max: 1000},
  'Reflectance RGB'
);

// Z-scored CHM
Map.addLayer(
  zStack.select('CHM_z').clip(aoi),
  {min: -2, max: 2},
  'Z-scored CHM'
);

// Example z-scored PCs
Map.addLayer(
  zStack.select(['PC1_z', 'PC2_z', 'PC3_z']).clip(aoi),
  {min: -2, max: 2},
  'Z-scored PCs'
);

// ------------------------------------------------------------
// Optional: sample the z-scored stack for k-means clustering
// ------------------------------------------------------------

var training = zStack.sample({
  region: aoi,
  scale: scale,
  numPixels: 5000,
  geometries: false
});

var num_clusters = 8;

var clusterer = ee.Clusterer.wekaKMeans(num_clusters).train(training);

var clustered = zStack.cluster(clusterer);

Map.addLayer(
  clustered.clip(aoi).randomVisualizer(),
  {},
  'K-means clusters'
);

// ------------------------------------------------------------
// Optional helper: add each cluster as a toggleable layer
// ------------------------------------------------------------
function showClusterMask(clusterId) {
  var mask = clustered.eq(clusterId).selfMask();

  Map.addLayer(
    mask.clip(aoi),
    {palette: ['yellow']},
    'Cluster ' + clusterId,
    false
  );
}

// Add one toggleable layer per cluster.
// Update the number if you used a different k in k-means.
for (var i = 0; i < num_clusters; i++) {
  showClusterMask(i);
}

// RGB bands.
var rgbBands = ['B053', 'B035', 'B019'];

// ------------------------------------------------------------
// Compute simple per-cluster summaries
// These can help support visual interpretation.
// ------------------------------------------------------------
var interpretationStack = reflImage
  .select(rgbBands)
  .addBands(chmImage.rename('CHM'))
  .addBands(clustered.rename('cluster'));

var sample = interpretationStack.sample({
  region: aoi,
  scale: scale,
  numPixels: 10000,
  geometries: false,
  seed: 42
});

var clusterIds = ee.List(sample.aggregate_array('cluster')).distinct().sort();
print('Cluster IDs', clusterIds);

var clusterSummaries = ee.FeatureCollection(
  clusterIds.map(function(id) {
    id = ee.Number(id);

    var subset = sample.filter(ee.Filter.eq('cluster', id));

    var stats = ee.Dictionary({
      cluster: id,
      count: subset.size(),
      mean_CHM: subset.aggregate_mean('CHM')
    });

    var bandStats = ee.Dictionary(
      ee.List(rgbBands).iterate(function(b, acc) {
        b = ee.String(b);
        acc = ee.Dictionary(acc);
        return acc.set(
          ee.String('mean_').cat(b),
          subset.aggregate_mean(b)
        );
      }, ee.Dictionary({}))
    );

    return ee.Feature(null, stats.combine(bandStats, true));
  })
);

print('Cluster summaries', clusterSummaries);

// ------------------------------------------------------------
// Manual semantic label assignment
// After reviewing the RGB image, CHM, cluster map, and
// cluster summaries, assign a class to each cluster.
// ------------------------------------------------------------

// Assign a semantic class to each cluster ID, using 4 classes:
// class 1 (shadows / water)
// class 2 (low veg dead / man-made)
// class 3 (low veg, healthy)
// class 4 (tall veg)

// The lists are matched by position:
// cluster 0 -> class 4 (tall veg)
// cluster 1 -> class 2 (low veg dead / man-made)
// cluster 2 -> class 1 (shadows / water)
// cluster 3 -> class 4 (tall veg)
// cluster 4 -> class 1 (shadows / water)
// cluster 5 -> class 3 (low veg, healthy)
// cluster 6 -> class 1 (shadows / water)
// cluster 7 -> class 4 (tall veg)

// make two lists to link the clusters and classes
var fromClusters = [0, 1, 2, 3, 4, 5, 6, 7];
var toClasses    = [4, 2, 1, 4, 1, 3, 1, 4];

var labeledClusters = clustered
  .remap(fromClusters, toClasses)
  .rename('class');

Map.addLayer(
  labeledClusters.clip(aoi),
  {
    min: 1,
    max: 4,
    palette: ['lightblue', 'orange', 'lightgreen', 'green']
  },
  'Labeled classes'
);

```

![k-Means Classes](kmeans-classes.png)
**Figure 4:** Classes from k-means clustering.

The clusters in the layer manager (Cluster 0 through Cluster 7) can be compared against the RGB and CHM layers to determine the appropratie class for each. The cluster summary table printed to the console shows the mean RGB reflectance and mean CHM height per cluster, and is a useful tool for deciding which semantic label to assign to each cluster. Clusters with near-zero CHM and low red/green reflectance are typically water or deep shadow. High CHM values reliably identify tall forest canopy. Low CHM with high visible reflectance points to impervious surfaces or exposed soil. The ambiguous cases, such as stressed vegetation, agricultural fields, and paved surfaces, often share similar spectral signatures and may be lumped into the same cluster. This is a known limitation of unsupervised classification without additional information.

Note that k-Means cluster IDs are arbitrary and will change between runs and with different random seeds, so the `remap` values in the labeling step will need to be updated any time `num_clusters` or the sample changes. The cluster summary printout and cluster layers are what guides that mapping each time.

### 3b. Make a confidence map of the clusters

For each pixel, the script computes the Euclidean distance to the centroid of its assigned cluster in z-scored feature space, then inverts and normalizes the result so that 1 = closest to the centroid (most confidently assigned) and 0 = farthest away (least confidently assigned). The result is displayed with a red–yellow–green palette from 0.8 to 1.0; values below 0.8 typically fall at class boundaries or on spectrally mixed surfaces.

```js
// ------------------------------------------------------------
// Cluster confidence map: distance from each pixel to its cluster centroid.
// ------------------------------------------------------------

// For each cluster, mask zStack to only that cluster's pixels,
// compute the per-band mean (= centroid), then calculate the
// Euclidean distance from every pixel to that centroid.
// The per-cluster distance images are mosaicked into one image.
var distanceToCentroid = ee.ImageCollection(
  ee.List.sequence(0, num_clusters - 1).map(function(k) {
    k = ee.Number(k);

    // Isolate pixels belonging to cluster k.
    var clusterMask = clustered.eq(k);
    var maskedStack = zStack.updateMask(clusterMask);

    // Compute the centroid: mean of each z-scored band within cluster k.
    var centroid = maskedStack.reduceRegion({
      reducer: ee.Reducer.mean(),
      geometry: aoi,
      scale: scale,
      maxPixels: 1e13,
      bestEffort: true
    });

    // Build a constant image from the centroid values.
    var centroidImage = ee.Image.constant(
      zStack.bandNames().map(function(b) {
        return ee.Number(centroid.get(b));
      })
    ).rename(zStack.bandNames());

    // Euclidean distance to this centroid, masked to cluster k only.
    return zStack.subtract(centroidImage)
      .pow(2)
      .reduce(ee.Reducer.sum())
      .sqrt()
      .updateMask(clusterMask);
  })
).mosaic();

// Normalize by the maximum distance in the AOI so confidence runs
// from 0 (farthest from centroid, least confident) to
// 1 (closest to centroid, most confident).
var maxDist = ee.Number(
  distanceToCentroid.reduceRegion({
    reducer: ee.Reducer.max(),
    geometry: aoi,
    scale: scale,
    maxPixels: 1e13,
    bestEffort: true
  }).get('sum')
);

var confidence = ee.Image(1)
  .subtract(distanceToCentroid.divide(maxDist))
  .rename('confidence');

Map.addLayer(
  confidence.clip(aoi),
  {min: 0.8, max: 1, palette: ['red', 'yellow', 'green']},
  'Confidence map',
  false
);
```

![k-Means Cluster Confidence](kmeans-confidence.png)
**Figure 5:** Confidence map of k-Means clusters.

Comparing against the RGB reflectance image, the lowest-confidence areas fall predominantly on the man-made surfaces in the northeast of the AOI, roads, and boats, as well as the agricultural fields (which we labeled as stressed vegetation). This is consistent with what the cluster summaries showed: those two cover types share similar spectral signatures. Both tend to have moderate reflectance and low CHM values, so they were grouped together rather than separated into distinct clusters. 

Two things are worth noting when interpreting this map. First, confidence is relative: it is normalized to the maximum intra-cluster distance observed in the AOI, so a confidence of 0.9 means "close to its centroid relative to the hardest case in the scene," not an absolute probability. Second, low confidence does not mean the labeling is wrong, it means the pixel is spectrally intermediate. Those pixels are the most informative targets for follow-up: adding training polygons in those locations for the supervised classifier in Section 4 is likely to have the greatest impact on accuracy.

Pixels with low confidence are spectrally intermediate rather than necessarily mislabeled. You can use the confidence layer to identify areas for closer inspection or to guide where to add training polygons.

## 4. Random Forest Supervised Classification

[Part 4 - Open In Code Editor](https://code.earthengine.google.com/3b6adba5e8554c30869895f99e326441)

While k-Means discovers structure without any prior knowledge, Random Forest is a supervised classifier that learns from labeled examples you provide. This makes it more precise for distinguishing classes that are spectrally similar but ecologically distinct (such as roads and stressed vegetation) because the training polygons directly show the classifier what each class looks like in feature space.

### 4a. Read in the feature stack using the top principal components + CHM, along with reference layers for drawing training polygons

**Note:** This script requires the `zStack_SERC_2022` asset exported in section 3a. Replace `<your-cloud-project>` in the `zStack` asset path with your own Google Cloud project ID.

This script reuses the `zStack` (z-scored PC1–PC5 + CHM) already built in section 3. Z-scoring is not required for Random Forest. Unlike k-Means, RF makes no assumptions about feature scale or distance, but since we already have it, we can re-use it. The classification results will be equivalent to training on an un-scaled feature stack; Random Forest's internal decision tree splits are invariant to rescaling the input features.

```js
// ------------------------------------------------------------
// Supervised classification from hand-labeled training areas.
// Loads the z-scored feature stack exported from section 3.
// Z-scoring is not required for Random Forest but is reused
// here to avoid rebuilding the same stack.
// ------------------------------------------------------------

// Define AOI.
var aoi = ee.Geometry.Rectangle([-76.5413, 38.8624, -76.5183, 38.8968]);

// Load the z-scored feature stack exported at the end of section 3.
// Update the asset path to match wherever you saved it.
var zStack = ee.Image('projects/<your-cloud-project>/assets/zStack_SERC_2022');

// Hyperspectral reflectance image for visual interpretation.
var reflImage = ee.Image(
  'projects/neon-prod-earthengine/assets/HSI_REFL/002/2022_SERC_6'
).clip(aoi);

print('Feature stack (z-scored)', zStack);
print('Feature stack band names', zStack.bandNames());

// Visualize CHM and reflectance for reference when drawing polygons.
Map.centerObject(aoi, 14);

Map.addLayer(
  zStack,
  {bands: ['CHM_z', 'PC1_z', 'PC2_z'], min: -1, max: 1},
  'Z-scored Feature Stack'
);

Map.addLayer(
  reflImage,
  {bands: ['B053', 'B035', 'B019'], min: 103, max: 1160},
  'RGB Reflectance'
);
```

![Feature Stack](feature-stack.png)
**Figure 6:** Feature stack layer for drawing training and validation polygons. The reflectance RGB layers and individual bands from the feature stack can be used as well.

### 4b. Select polygons representing different land cover types

To train the classifier, you need labeled examples of each land cover type. Here, five classes are defined: water, man-made surfaces, stressed vegetation, low vegetation, and forest. Each class is represented by several rectangles spread across the AOI (five per class, plus nine smaller rectangles for man-made surfaces, which occupy only small patches in this scene), drawn over areas that are clearly identifiable in the RGB reflectance image and the CHM. Using several polygons per class captures more of each class's natural variability (for example, different roof materials or field conditions) than one or two large polygons. The polygons are given a numeric `class` property and merged into a single `FeatureCollection` that will be sampled in the next step. If you want to experiment with your own training areas, you can draw new polygons directly in the Code Editor's geometry tools and assign them the same `class` values.

For accuracy assessment, prepare a second separate `FeatureCollection` of validation polygons drawn in different locations than the training polygons, with the same numeric `class` properties (1–5). Keeping training and validation polygons spatially separate will provide a more reliable accuracy assessment.

```js
// ------------------------------------------------------------
// Define training polygons
// Draw these in the Code Editor or replace the rectangles below.
// Each polygon needs a numeric class property (1-5).
// ------------------------------------------------------------

// Helper to build a class FeatureCollection from a list of rectangles,
// each given as [xMin, yMin, xMax, yMax] in longitude/latitude.
function rectanglesToClass(rectangles, classId) {
  return ee.FeatureCollection(rectangles.map(function(coords) {
    return ee.Feature(ee.Geometry.Rectangle(coords, null, false), {class: classId});
  }));
}

// Rectangles within each class are the same size, so each contributes
// a similar share of that class's training samples.

// Water: 120 x 120 m
var water = rectanglesToClass([
  [-76.535599, 38.889989, -76.534215, 38.891068],
  [-76.531308, 38.885713, -76.529923, 38.886793],
  [-76.524270, 38.877027, -76.522885, 38.878107],
  [-76.524613, 38.863762, -76.523228, 38.864842],
  [-76.533711, 38.864398, -76.532326, 38.865477]
], 1);

// Man-made: up to 10 x 10 m. Built surfaces in the AOI are small, so this
// class uses more, smaller rectangles than the others.
var manMade = rectanglesToClass([
  [-76.525704, 38.892151, -76.525589, 38.892241],
  [-76.525017, 38.892735, -76.524901, 38.892825],
  [-76.521275, 38.889626, -76.521159, 38.889716],
  [-76.529820, 38.889233, -76.529704, 38.889322],
  [-76.528521, 38.889454, -76.528406, 38.889544],
  [-76.530846, 38.893564, -76.530746, 38.893643],
  [-76.521705, 38.893442, -76.521590, 38.893532],
  [-76.518568, 38.893743, -76.518488, 38.893810],
  [-76.522632, 38.890251, -76.522538, 38.890328]
], 2);

// Stressed vegetation: 40 x 40 m
var stressedVeg = rectanglesToClass([
  [-76.527858, 38.878639, -76.527396, 38.878999],
  [-76.538175, 38.877190, -76.537713, 38.877550],
  [-76.522876, 38.871269, -76.522414, 38.871628],
  [-76.535245, 38.869984, -76.534783, 38.870344],
  [-76.532047, 38.873409, -76.531586, 38.873768]
], 3);

// Low vegetation: 30 x 30 m
var lowVeg = rectanglesToClass([
  [-76.541234, 38.887893, -76.540887, 38.888163],
  [-76.527351, 38.888851, -76.527004, 38.889121],
  [-76.533291, 38.875922, -76.532945, 38.876192],
  [-76.539783, 38.865901, -76.539437, 38.866171],
  [-76.538378, 38.865050, -76.538032, 38.865319]
], 4);

// Forest: 100 x 100 m
var forest = rectanglesToClass([
  [-76.540526, 38.874862, -76.539373, 38.875762],
  [-76.540204, 38.868998, -76.539051, 38.869898],
  [-76.522373, 38.868079, -76.521219, 38.868979],
  [-76.529432, 38.865824, -76.528279, 38.866724],
  [-76.540908, 38.892139, -76.539753, 38.893039]
], 5);

var trainingPolygons = water
  .merge(manMade)
  .merge(stressedVeg)
  .merge(lowVeg)
  .merge(forest);

Map.addLayer(trainingPolygons, {color: 'white', opacity: 0.25}, 'Training polygons');
```

Next, create separate validation polygons, which will be used to test on to assess the accuracy of the classification.

```js
// ------------------------------------------------------------
// Define validation polygons
// These should be in separate areas from the training polygons.
// Each polygon needs a numeric class property (1-5).
// Rectangles use the same [xMin, yMin, xMax, yMax] format and
// rectanglesToClass helper as the training polygons.
// ------------------------------------------------------------

// Water: 80 x 80 m
var waterValidation = rectanglesToClass([
  [-76.524103, 38.884329, -76.523180, 38.885049],
  [-76.521442, 38.874273, -76.520519, 38.874993],
  [-76.525433, 38.868593, -76.524510, 38.869313],
  [-76.537278, 38.887101, -76.536355, 38.887821],
  [-76.529167, 38.894383, -76.528244, 38.895103]
], 1);

// Man-made: up to 10 x 10 m
var manMadeValidation = rectanglesToClass([
  [-76.531205, 38.874653, -76.531090, 38.874743],
  [-76.519255, 38.894215, -76.519174, 38.894282],
  [-76.519507, 38.893271, -76.519416, 38.893342],
  [-76.519331, 38.890890, -76.519266, 38.890947],
  [-76.518419, 38.891187, -76.518336, 38.891249],
  [-76.521915, 38.888628, -76.521816, 38.888705],
  [-76.533149, 38.895924, -76.533074, 38.895983],
  [-76.537225, 38.867361, -76.537147, 38.867425],
  [-76.534632, 38.863402, -76.534516, 38.863492],
  [-76.540386, 38.864386, -76.540298, 38.864453]
], 2);

// Stressed vegetation: 50 x 50 m
var stressedVegValidation = rectanglesToClass([
  [-76.529425, 38.869479, -76.528848, 38.869928],
  [-76.535723, 38.872202, -76.535146, 38.872652],
  [-76.530061, 38.873640, -76.529484, 38.874090],
  [-76.526864, 38.874408, -76.526287, 38.874858],
  [-76.531102, 38.877624, -76.530525, 38.878074]
], 3);

// Low vegetation: 20 x 20 m
var lowVegValidation = rectanglesToClass([
  [-76.532220, 38.874636, -76.531989, 38.874816],
  [-76.538614, 38.863827, -76.538384, 38.864007],
  [-76.521362, 38.891931, -76.521131, 38.892106],
  [-76.526048, 38.893968, -76.525817, 38.894148],
  [-76.533669, 38.874675, -76.533438, 38.874855]
], 4);

// Forest: 50 x 50 m
var forestValidation = rectanglesToClass([
  [-76.521331, 38.890723, -76.520754, 38.891173],
  [-76.530552, 38.891934, -76.529975, 38.892384],
  [-76.534818, 38.878631, -76.534241, 38.879081],
  [-76.538316, 38.882657, -76.537739, 38.883107],
  [-76.519399, 38.888710, -76.518822, 38.889160]
], 5);

var validationPolygons = waterValidation
  .merge(manMadeValidation)
  .merge(stressedVegValidation)
  .merge(lowVegValidation)
  .merge(forestValidation);

Map.addLayer(validationPolygons, {color: 'yellow', opacity: 0.25}, 'Validation polygons');
```

![Training and Validation Polygons](training-validation-polygons.png)
**Figure 7:** Training and validation polygons used for classification and assessment.

### 4c. Classification

With training polygons defined, this script samples `zStack` within the polygons and trains a Random Forest classifier with 100 trees. Because the polygons differ in size, sampling every pixel would let the largest polygons (water and forest) dominate both training and accuracy metrics. Instead, `stratifiedSample` draws a fixed number of random pixels per class, so each class contributes equally (a class with fewer pixels than requested contributes all of its pixels). Accuracy is evaluated using a separate set of validation polygons drawn in different locations from the training polygons. This produces a spatially independent test set, avoiding the inflated accuracy that results from randomly splitting pixels within the same polygons used for training. Random Forest is a good default choice here because it is robust to the class imbalance typical of land cover datasets and its tree-based splits are unaffected by feature scaling.

```js
// ------------------------------------------------------------
// Random Forest Classification using the z-scored feature stack.
// ------------------------------------------------------------

// ------------------------------------------------------------
// Helper to draw a class-balanced sample of zStack pixels from polygons.
// The polygons are converted to a class image (pixels outside the
// polygons are masked), then stratifiedSample draws up to
// pointsPerClass random pixels from each class.
// ------------------------------------------------------------
function sampleByClass(polygons, pointsPerClass) {
  var classImage = polygons
    .reduceToImage({properties: ['class'], reducer: ee.Reducer.first()})
    .toInt()
    .rename('class');

  return zStack.addBands(classImage).stratifiedSample({
    numPoints: pointsPerClass,
    classBand: 'class',
    region: polygons.geometry(),
    scale: 1,
    seed: 42,
    geometries: true,
    tileScale: 4
  });
}

// Sample training pixels from the training polygons.
var trainSet = sampleByClass(trainingPolygons, 500);

// ------------------------------------------------------------
// Create the validationSet from spatially independent validation polygons
// These must be drawn in different locations from the training polygons,
// with the same numeric 'class' property (1=water, 2=manMade, 3=stressedVeg,
// 4=lowVeg, 5=forest).
// ------------------------------------------------------------
var validationSet = sampleByClass(validationPolygons, 200);

// Print per-class sample counts to confirm the classes are balanced.
// Classes whose polygons contain fewer pixels than requested will
// show lower counts.
var classIds = [1, 2, 3, 4, 5];
var classNames = ['water', 'manMade', 'stressedVeg', 'lowVeg', 'forest'];
print('Total training samples', trainSet.size());
print('Total validation samples', validationSet.size());
classIds.forEach(function(c, i) {
  print(
    classNames[i] + ' (train, validation)',
    trainSet.filter(ee.Filter.eq('class', c)).size(),
    validationSet.filter(ee.Filter.eq('class', c)).size()
  );
});

// ------------------------------------------------------------
// Train the Random Forest classifier
// ------------------------------------------------------------
var classifier = ee.Classifier.smileRandomForest({
  numberOfTrees: 100,
  seed: 42
}).train({
  features: trainSet,
  classProperty: 'class',
  inputProperties: zStack.bandNames()
});

// ------------------------------------------------------------
// Classify the full image
// classes are 1. water, 2. man made, 3. stressed veg, 4. low veg, 5. forest
// ------------------------------------------------------------
var classified = zStack.classify(classifier).rename('class');

Map.addLayer(
  classified.clip(aoi),
  {
    min: 1,
    max: 5,
    palette: ['lightblue', 'grey', 'orange', 'lightgreen', 'darkgreen']
  },
  'Supervised classes'
);
```

![Classification](supervised-classes.png)
**Figure 8:** Random forest classification.

### 4d. Assess the classification results

The spatially independent validation polygons are used here to evaluate how well the classifier generalizes to new locations. Running those pixels through the trained model and comparing predicted labels against known labels produces a confusion matrix, a table where rows represent true classes and columns represent predicted classes. Diagonal cells are correct predictions; off-diagonal cells are errors.

Three summary metrics are printed:

- **Overall accuracy:** the fraction of all validation pixels that were correctly classified. Straightforward but can be misleading if classes are imbalanced (e.g., if forest covers 80% of the AOI, a classifier that predicts "forest" everywhere would score 80% overall accuracy while being useless for other classes).
- **Producer's accuracy (recall):** for each class, the fraction of true pixels of that class that were correctly identified. Low producer's accuracy for a class means the classifier is frequently missing it (errors of omission). This is the most useful per-class diagnostic for this dataset.
- **Consumer's accuracy (precision):** for each class, the fraction of pixels predicted as that class that are actually that class. Low consumer's accuracy means the classifier is mislabeling other classes as this one (errors of commission).

```js
// ------------------------------------------------------------
// Evaluate on held-out validation data
// ------------------------------------------------------------
var validated = validationSet.classify(classifier);

var confusion = validated.errorMatrix('class', 'classification');
print('Confusion matrix', confusion);
print('Overall accuracy', confusion.accuracy());
print('Recall:', confusion.producersAccuracy());
print('Precision:', confusion.consumersAccuracy());
```

The confusion matrix and accuracy metrics are calculated from the separate validation polygons, so the results will depend on where those polygons are drawn and how representative they are. Review producer's and consumer's accuracy for each class to identify omissions and confusions; if a class performs poorly, add representative training polygons and retain separate validation areas for evaluation.

Keep in mind that these metrics are indicative rather than a rigorous estimate of map accuracy. Pixels within the same polygon are spatially correlated, so each polygon behaves more like a single sample than hundreds of independent ones, and hand-drawn polygons tend to fall on homogeneous, easy-to-classify areas rather than on edges and mixed pixels where errors concentrate. Using several smaller validation polygons per class, spread across the AOI, reduces this bias. For a formal accuracy assessment, the recommended approach is a stratified random sample of points drawn from the classified map, with each point labeled independently by visual interpretation (see [Olofsson et al., 2014](https://doi.org/10.1016/j.rse.2014.02.015)).

## 5. Discussion

### Comparing k-Means and Random Forest Classifications

The two classifiers reflect a fundamental trade-off between effort and precision:

| | k-Means | Random Forest |
|---|---|---|
| Labels required? | None (fully unsupervised) | Yes - training polygons per class |
| Output classes | Arbitrary clusters needing manual interpretation | Named, semantically defined classes |
| Class boundaries | Set by spectral distance in feature space | Set by labeled examples |
| Accuracy assessment | Not directly possible without ground truth, can make a confidence map | Standard (confusion matrix, accuracy metrics) |
| Best use case | Exploratory analysis, unknown classes | Production mapping, when classes are defined |

For this AOI, k-Means with 8 clusters does a reasonable job separating water, tall forest, and low vegetation, but tends to lump spectrally similar surfaces (such as the stressed crops, bare soil, and paved surfaces) into the same cluster. Random Forest, given explicit examples of each class, can more reliably distinguish those ambiguous types, particularly when the CHM provides structural information that spectral bands alone cannot resolve (e.g., tall-canopy forest vs. shorter herbaceous vegetation).

A practical workflow is to run k-Means first as an exploratory step to understand the spectral diversity in the scene, then use it to guide where to place training polygons for the supervised classifier. In addition to remote sensing data, NEON also provides observational and instrumented data, including vegetation structure information. For an example of how to carry out species classification using NEON vegetation structure data paired with the remote sensing data, please see the following tutorial: [Random Forest Species Classification using AOP and TOS data in GEE](https://www.neonscience.org/resources/learning-hub/tutorials/aop-gee-random-forest-classification).

### When does running PCA help?

For both classifiers, PCA provides two concrete benefits with NEON hyperspectral data:

**1. Memory and compute efficiency.** Running k-Means or `sampleRegions` directly on 426 raw bands would be very slow and may hit Earth Engine's memory limits. With 5 PCs, the same information is encoded in a fraction of the data volume.

**2. Potential noise reduction.** Hyperspectral sensors record across a broad range of the electromagnetic spectrum, including atmospheric water vapor absorption bands (~1340-1445 nm and 1790-1955 nm) where the signal-to-noise ratio drops sharply and bands carry little surface information. These bands are set to -100 in the GEE datasets, so their zero variance means they do not contribute useful information to covariance-based PCA. However, PCA maximizes variance, not signal quality: noisy bands near the spectral edges can still have substantial influence on the leading components. Inspecting the PCA loadings and excluding known noisy edge bands before analysis can be a useful refinement.

Additionally, for k-Means, there is another benefit:

**3. De-correlation for k-Means.** Adjacent hyperspectral bands are highly correlated; the same information is repeated dozens of times across the spectrum. k-Means treats each band as an independent dimension, so feeding it 426 correlated bands means the clustering is dominated by whichever spectral regions happen to have the most redundant coverage. PCA-transformed bands are by construction uncorrelated, so each PC contributes genuinely new information to the distance calculation.

For Random Forest, the benefit of decorrelation is less critical. The algorithm is designed to select informative features and is relatively robust to redundant inputs, but the compute and memory savings alone justify the PCA step for 426-band data in Earth Engine.

**When you might skip PCA:** if you are working with a small number of bands (e.g., a 10-band multispectral image), PCA is usually not worth the added complexity. It becomes increasingly valuable as band count grows above ~20–30, and can be helpful for full hyperspectral stacks like NEON's.

## Recap

In this tutorial, you applied Principal Component Analysis (PCA) to NEON's 426-band hyperspectral reflectance data to produce a compact, memory-efficient feature set, then combined it with a lidar-derived Canopy Height Model to classify land cover using both k-Means unsupervised clustering and a Random Forest supervised classifier. You used a representative pixel sample to compute PCA statistics without exceeding Earth Engine's memory limits, and generated a per-pixel confidence map to identify ambiguous cluster assignments. The discussion compared the trade-offs between the two classifiers and explained why PCA is particularly valuable for NEON's hyperspectral data, which contains hundreds of bands.

## Additional Resources

If you are interested in learning more about working with NEON data in GEE, or in other programming languages (e.g. R, Python) please see the following tutorials and tutorial series, hosted by NEON, or check out NEON's [Learning Hub](https://www.neonscience.org/resources/learning-hub).

1. [Intro to AOP Data in Google Earth Engine (GEE) Tutorial Series](https://www.neonscience.org/resources/learning-hub/tutorials/intro-aop-data-google-earth-engine-gee-tutorial-series)
2. [Intro to AOP Datasets in Google Earth Engine (GEE) Python](https://www.neonscience.org/resources/learning-hub/tutorials/aop-gee-py-intro)
3. [Get Started with NEON Data: A Series of Data Tutorials](https://www.neonscience.org/resources/learning-hub/tutorials/get-started-neon-data-series-data-tutorials)
