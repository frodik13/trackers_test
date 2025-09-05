use opencv::core::{Ptr, Rect};
use opencv::tracking::TrackerKCF_Params;
use opencv::{prelude::*};

pub struct ObjectTracker {
    tracker: Ptr<opencv::tracking::TrackerKCF>,
}

impl ObjectTracker {
    pub fn new(initial_bbox: Rect, frame: &Mat) -> opencv::Result<Self> {
        let params = TrackerKCF_Params {
            detect_thresh: 0.07,
            sigma: 1.043590774305246,
            lambda: 3e-07,
            interp_factor: 0.065,
            output_sigma_factor: 0.03,
            pca_learning_rate: 0.5,
            resize: true,
            split_coeff: false,
            wrap_kernel: false,
            compress_feature: false,
            max_patch_size: 3200,
            compressed_size: 1,
            desc_pca: 2,
            desc_npca: 1,
        };
        let mut tracker = opencv::tracking::TrackerKCF::create(params).unwrap();
        tracker.init(frame, initial_bbox)?;
        Ok(Self { tracker })
    }

    pub fn update(&mut self, frame: &Mat) -> opencv::Result<Option<Rect>> {
        let mut bbox = Rect::default();
        let ok = self.tracker.update(&frame, &mut bbox)?;
        if ok { Ok(Some(bbox)) } else { Ok(None) }
    }
}
