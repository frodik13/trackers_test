use crate::utils::mat_to_ndarray4;
use opencv::core::{Ptr, Rect};
use opencv::prelude::*;
use opencv::tracking::{ TrackerKCF, TrackerKCF_Params};
use opencv::video::{TrackerDaSiamRPN, TrackerDaSiamRPN_Params, TrackerNano, TrackerNano_Params, TrackerVit, TrackerVit_Params, TrackerMIL, TrackerMIL_Params, TrackerGOTURN, TrackerGOTURN_Params};
use ort::session::Session;
use ort::value::TensorRef;
use std::path::Path;
use ticky::Stopwatch;

pub trait Tracker {
    fn new(initial_bbox: Rect, frame: &Mat) -> opencv::Result<Self>
    where
        Self: Sized;
    fn update(&mut self, frame: &Mat) -> opencv::Result<Option<Rect>>;
}

pub struct ObjectTracker {
    tracker: Ptr<opencv::tracking::TrackerKCF>,
}

impl Tracker for ObjectTracker {
    fn new(initial_bbox: Rect, frame: &Mat) -> opencv::Result<Self> {
        let params = TrackerKCF_Params {
            detect_thresh: 0.07,       // 0.5
            sigma: 1.043590774305246,  // 0.2
            lambda: 3e-07,             // 0.0001
            interp_factor: 0.065,      // 0.075
            output_sigma_factor: 0.03, // 0.0625
            pca_learning_rate: 0.5,    // 0.15
            resize: true,              // true
            split_coeff: false,        // true
            wrap_kernel: false,        // false
            compress_feature: false,   // true
            max_patch_size: 3200,      // 6400
            compressed_size: 1,        // 2
            desc_pca: 2,               // 2
            desc_npca: 1,              // 1
        };
        // let def_param = TrackerKCF_Params::default()?;
        let mut tracker = opencv::tracking::TrackerKCF::create(params)?;
        tracker.init(frame, initial_bbox)?;
        Ok(Self { tracker })
    }

    fn update(&mut self, frame: &Mat) -> opencv::Result<Option<Rect>> {
        let mut bbox = Rect::default();
        let ok = self.tracker.update(&frame, &mut bbox)?;
        if ok { Ok(Some(bbox)) } else { Ok(None) }
    }
}

pub struct SiamRPN {
    tracker: Ptr<TrackerDaSiamRPN>,
}

impl Tracker for SiamRPN {
    fn new(initial_bbox: Rect, frame: &Mat) -> opencv::Result<Self> {
        let model_siam_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("dasiamrpn_model.onnx");

        let cls1 = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("dasiamrpn_kernel_cls1.onnx");

        let r1 = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("dasiamrpn_kernel_r1.onnx");

        let mut param = TrackerDaSiamRPN_Params::default()?;
        param.set_model(model_siam_path.to_str().unwrap());
        param.set_kernel_cls1(cls1.to_str().unwrap());
        param.set_kernel_r1(r1.to_str().unwrap());
        let mut tracker = TrackerDaSiamRPN::create(&param)?;
        tracker.init(frame, initial_bbox)?;
        Ok(Self { tracker })
    }

    fn update(&mut self, frame: &Mat) -> opencv::Result<Option<Rect>> {
        let mut bbox = Rect::default();
        let mut sw = Stopwatch::start_new();
        let ok = self.tracker.update(&frame, &mut bbox)?;
        sw.stop();
        // println!("updated {}", sw.elapsed.as_millis());
        let v = self.tracker.get_tracking_score()?;
        println!("get tracking score: {}", v);
        if v < 0.3 {
            return Ok(None);
        }
        if ok { Ok(Some(bbox)) } else { Ok(None) }
    }
}

pub struct NanoTrack {
    tracker: Ptr<TrackerNano>,
}

impl Tracker for NanoTrack {
    fn new(initial_bbox: Rect, frame: &Mat) -> opencv::Result<Self>
    where
        Self: Sized,
    {
        let head = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("nanotrack_head_sim.onnx");
        let backbone = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("nanotrack_backbone_sim.onnx");

        let mut param = TrackerNano_Params::default()?;
        param.set_backbone(backbone.to_str().unwrap());
        param.set_neckhead(head.to_str().unwrap());

        let mut tracker = TrackerNano::create(&param)?;
        tracker.init(frame, initial_bbox)?;
        Ok(Self { tracker })
    }

    fn update(&mut self, frame: &Mat) -> opencv::Result<Option<Rect>> {
        let mut bbox = Rect::default();
        let mut sw = Stopwatch::start_new();
        let ok = self.tracker.update(&frame, &mut bbox)?;
        sw.stop();
        // println!("updated {}", sw.elapsed.as_millis());
        let v = self.tracker.get_tracking_score()?;
        println!("get tracking score: {}", v);
        if v < 0.7 {
            return Ok(None);
        }
        if ok { Ok(Some(bbox)) } else { Ok(None) }
    }
}

pub  struct VIT {
    tracker: Ptr<TrackerVit>,
}

impl Tracker for VIT {
    fn new(initial_bbox: Rect, frame: &Mat) -> opencv::Result<Self>
    where
        Self: Sized
    {
        let net = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("object_tracking_vittrack_2023sep.onnx");
        let mut param = TrackerVit_Params::default()?;
        param.set_net(net.to_str().unwrap());

        let mut tracker = TrackerVit::create(&param)?;
        tracker.init(frame, initial_bbox)?;
        Ok(Self { tracker })
    }

    fn update(&mut self, frame: &Mat) -> opencv::Result<Option<Rect>> {
        let mut bbox = Rect::default();
        //let mut sw = Stopwatch::start_new();
        let ok = self.tracker.update(&frame, &mut bbox)?;
        //sw.stop();
        //println!("updated {}", sw.elapsed.as_millis());

        let v = self.tracker.get_tracking_score()?;
        println!("get tracking score: {}", v);
        if v < 0.3 {
            return Ok(None);
        }

        if ok { Ok(Some(bbox)) } else { Ok(None) }
    }
}

pub struct GOTURN {
    tracker: Ptr<TrackerGOTURN>,
}

impl Tracker for GOTURN {
    fn new(initial_bbox: Rect, frame: &Mat) -> opencv::Result<Self>
    where
        Self: Sized
    {
        // let goturn = Path::new(env!("CARGO_MANIFEST_DIR"))
        //     .join("models")
        //     .join("goturn.prototxt");
        // let bin = Path::new(env!("CARGO_MANIFEST_DIR"))
        //     .join("models")
        //     .join("goturn.caffemodel");

        let mut param = TrackerGOTURN_Params::default()?;
        // param.set_model_txt(goturn.to_str().unwrap());
        // param.set_model_bin(bin.to_str().unwrap());
        let mut tracker = TrackerGOTURN::create(&param)?;
        tracker.init(frame, initial_bbox)?;
        Ok(Self { tracker })
    }

    fn update(&mut self, frame: &Mat) -> opencv::Result<Option<Rect>> {
        let mut bbox = Rect::default();
        let mut sw = Stopwatch::start_new();
        let ok = self.tracker.update(&frame, &mut bbox)?;
        sw.stop();
        println!("updated {}", sw.elapsed.as_millis());

        // let v = self.tracker.()?;
        // println!("get tracking score: {}", v);
        // if v < 0.3 {
        //     return Ok(None);
        // }

        if ok { Ok(Some(bbox)) } else { Ok(None) }
    }
}

pub struct NanoTrackWithSiamRPN {
    first_tracker: Ptr<TrackerNano>,
    second_tracker: Ptr<TrackerDaSiamRPN>,
}

impl Tracker for NanoTrackWithSiamRPN {
    fn new(initial_bbox: Rect, frame: &Mat) -> opencv::Result<Self>
    where
        Self: Sized
    {
        let head = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("nanotrack_head_sim.onnx");
        let backbone = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("nanotrack_backbone_sim.onnx");

        let mut param = TrackerNano_Params::default()?;
        param.set_backbone(backbone.to_str().unwrap());
        param.set_neckhead(head.to_str().unwrap());

        let mut first_tracker = TrackerNano::create(&param)?;
        first_tracker.init(frame, initial_bbox)?;

        let model_siam_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("dasiamrpn_model.onnx");

        let cls1 = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("dasiamrpn_kernel_cls1.onnx");

        let r1 = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join("dasiamrpn_kernel_r1.onnx");

        let mut param = TrackerDaSiamRPN_Params::default()?;
        param.set_model(model_siam_path.to_str().unwrap());
        param.set_kernel_cls1(cls1.to_str().unwrap());
        param.set_kernel_r1(r1.to_str().unwrap());
        let second_tracker = TrackerDaSiamRPN::create(&param)?;

        Ok(Self { first_tracker, second_tracker })
    }

    fn update(&mut self, frame: &Mat) -> opencv::Result<Option<Rect>> {
        let mut bbox = Rect::default();
        //let mut sw = Stopwatch::start_new();
        let ok = self.first_tracker.update(&frame, &mut bbox)?;
        //sw.stop();
        // println!("updated {}", sw.elapsed.as_millis());
        let v = self.first_tracker.get_tracking_score()?;
        println!("get tracking score: {}", v);
        if v < 0.85 {
            println!("init second_tracker");
            self.second_tracker.init(&frame, bbox)?;
            let ok = self.second_tracker.update(&frame, &mut bbox)?;

            let v = self.second_tracker.get_tracking_score()?;
            return if v < 0.7 {
                Ok(None)
            } else {
                Ok(Some(bbox))
            }

        }
        if ok { Ok(Some(bbox)) } else { Ok(None) }
    }
}
