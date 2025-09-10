use crate::inference::YoloV8;
use crate::trackers::{GOTURN, NanoTrack, ObjectTracker, SiamRPN, Tracker, VIT, NanoTrackWithSiamRPN};
use crate::utils::{
    draw_bboxes, iou, mat_to_ndarray, mat_to_ndarray2, mat_to_ndarray3, mat_to_ndarray4,
};
use opencv::core::{Rect, Scalar, get_tick_count, get_tick_frequency};
use opencv::prelude::*;
use opencv::videoio::VideoCapture;
use opencv::{highgui, imgproc, videoio};
use std::path::Path;

mod inference;
mod labels;
mod trackers;
mod utils;

fn main() -> opencv::Result<()> {
    let model_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("models")
        .join("yolov8n.onnx");

    let video_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("video")
        .join("11.mp4");
    let mut yolo = YoloV8::new(model_path.to_str().unwrap()).unwrap();

    let mut cap = VideoCapture::from_file(video_path.to_str().unwrap(), videoio::CAP_ANY)?;

    if !cap.is_opened()? {
        panic!("could not open video");
    }

    let mut tracker: Option<NanoTrackWithSiamRPN> = None;

    let mut last_bbox: Option<Rect> = None;

    let mut frame = Mat::default();
    // let t = get_tick_count()? as f64;
    cap.read(&mut frame)?;
    if frame.empty() {
        panic!("empty frame");
    }

    let roi = highgui::select_roi("Select object", &frame, false, false, false)?;
    tracker = Some(NanoTrackWithSiamRPN::new(roi, &frame)?);

    let mut frame_idx = 0;
    loop {
        // if !detection_any_frames(&mut cap, &mut yolo)? {
        //     break;
        // }
        let mut frame = Mat::default();
        // let t = get_tick_count()? as f64;
        cap.read(&mut frame)?;
        if frame.empty() {
            continue;
        }

        // let fps = get_tick_frequency()? / (get_tick_count()? as f64 - t);
        // println!("FPS: {}", fps);
        if let Some(t) = tracker.as_mut() {
            if let Some(bbox) = t.update(&frame)? {
                imgproc::rectangle(
                    &mut frame,
                    bbox,
                    Scalar::new(0.0, 255., 0., 0.),
                    2,
                    imgproc::LINE_8,
                    0,
                )?;
                last_bbox = Some(bbox);
            } else {
                tracker = None;
                frame_idx = 0;
            }
        }

        if tracker.is_none() {
            frame_idx += 1;
            if frame_idx % 5 == 0 {
                let input = mat_to_ndarray4(&frame, 640, 640);
                let boxes = yolo.infer2(&input, frame.cols(), frame.rows());

                let mut candidate: Option<Rect> = None;

                if let Some(prev_bbox) = last_bbox {
                    let mut best_iou = 0.0;
                    for b in &boxes {
                        let new_bbox = Rect::new(
                            b.x1 as i32,
                            b.y1 as i32,
                            (b.x2 -b.x1) as i32,
                            (b.y2 -b.y1) as i32,
                        );
                        let iou_val = iou(&prev_bbox, &new_bbox);
                        if iou_val > best_iou {
                            best_iou = iou_val;
                            candidate = Some(new_bbox);
                        }
                    }
                }

                if candidate.is_none() {
                    if let Some(first) = boxes.first() {
                        candidate = Some(Rect::new(
                            first.x1 as i32,
                            first.y1 as i32,
                            (first.x2 - first.x1) as i32,
                            (first.y2 - first.y1) as i32,
                        ));
                    }
                }

                if let Some(candidate) = candidate {
                    tracker = Some(NanoTrackWithSiamRPN::new(candidate, &frame)?);
                }

                // if let Some(first) = boxes.first() {
                //     let bbox = Rect::new(
                //         first.x1 as i32,
                //         first.y1 as i32,
                //         (first.x2 - first.x1) as i32,
                //         (first.y2 - first.y1) as i32,
                //     );
                //     tracker = Some(NanoTrackWithSiamRPN::new(bbox, &frame)?);
                // }
            }
        }

        highgui::imshow("YOLOv8 Video", &frame)?;

        if highgui::wait_key(20)? == 27 {
            break;
        }
    }

    Ok(())
}

fn detection_any_frames(cap: &mut VideoCapture, yolo: &mut YoloV8) -> opencv::Result<bool> {
    let mut frame = Mat::default();
    cap.read(&mut frame)?;
    if frame.empty() {
        return Ok(false);
    }
    //sw.restart();
    //println!("start: {:?}", sw.elapsed.as_millis());
    let (w, h) = (frame.cols(), frame.rows());

    //sw.stop();
    //println!("stop w & h: {:?}", sw.elapsed.as_millis());
    //sw.restart();
    let input = mat_to_ndarray4(&frame, 640, 640);

    //sw.stop();
    //println!("stop mat_to_ndarray: {:?}", sw.elapsed.as_millis());
    //sw.restart();
    let boxes = yolo.infer2(&input, w, h);
    //sw.stop();
    //println!("stop yolo.infer: {:?}", sw.elapsed.as_millis());

    //sw.restart();
    let _ = draw_bboxes(&mut frame, &boxes, &labels::YOLOV8_CLASS_LABELS);

    //sw.stop();
    //println!("stop draw_bboxes: {:?}", sw.elapsed.as_millis());
    //sw.restart();
    highgui::imshow("YOLOv8 Video", &frame)?;

    //sw.stop();
    //println!("stop highgui::imshow: {:?}", sw.elapsed.as_millis());
    //println!("==================================================");

    if highgui::wait_key(1)? != 27 {
        return Ok(true);
    }

    Ok(false)
}

// fn detection_and_tracking_with_kcf(
//     cap: &mut VideoCapture,
//     yolo: &mut YoloV8,
//     tracker: &mut Option<ObjectTracker>,
// ) -> opencv::Result<bool> {
//     let mut frame = Mat::default();
//     cap.read(&mut frame)?;
//     if frame.empty() {
//         return Ok(false);
//     }
//
//     if let Some(t) = tracker.as_mut() {
//         if let Some(bbox) = t.update(&frame)? {
//             imgproc::rectangle(
//                 &mut frame,
//                 bbox,
//                 Scalar::new(0.0, 255., 0., 0.),
//                 2,
//                 imgproc::LINE_8,
//                 0,
//             )?;
//         } else {
//             tracker = None;
//         }
//     }
//
//     if tracker.is_none() {
//         let input = mat_to_ndarray4(&frame);
//         let boxes = yolo.infer2(&input, frame.cols(), frame.rows());
//
//         if let Some(first) = boxes.first() {
//             let bbox = Rect::new(
//                 first.x1 as i32,
//                 first.y1 as i32,
//                 (first.x2 - first.x1) as i32,
//                 (first.y2 - first.y1) as i32,
//             );
//             tracker = Some(ObjectTracker::new(bbox, &frame)?);
//         }
//     }
//
//     highgui::imshow("YOLOv8 Video", &frame)?;
//
//     if highgui::wait_key(20)? == 27 {
//         return Ok(true);
//     }
//
//     Ok(false)
// }
