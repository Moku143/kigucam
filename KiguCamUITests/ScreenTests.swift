import XCTest

final class ScreenTests: XCTestCase {
    private func shot(_ name: String) {
        let kept = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
        kept.name = name
        kept.lifetime = .keepAlways
        add(kept)
    }

    /// The simulator has no camera: the app gets one picture as the photo taken, and the same one as the video.
    func testPhotoWearsEveryMaskAndTheViewfinderDoesToo() throws {
        let app = XCUIApplication()
        let picture = try XCTUnwrap(Bundle(for: Self.self).path(forResource: "woman", ofType: "jpg"))
        app.launchEnvironment = ["TEST_PHOTO": picture, "TEST_FRAME": picture]
        app.launch()
        for name in ["보리", "설아", "유자", "노을"] {
            if name != "보리" { app.buttons["\(name) 탈"].tap() }
            XCTAssertTrue(app.descendants(matching: .any)["\(name) 탈을 쓴 사진"].waitForExistence(timeout: 90))
            shot("screen-result-\(name)")
        }
        app.buttons["인식 보기"].tap()
        XCTAssertTrue(app.buttons["탈 보기"].waitForExistence(timeout: 5))
        shot("screen-recognition")
        app.buttons["다시 찍기"].tap()
        XCTAssertTrue(app.buttons["사진 찍기"].waitForExistence(timeout: 10))
        sleep(12)                                                              // the video is drawn off the main thread, slowly in a simulator
        shot("screen-camera")
        app.sliders["탈 크기"].adjust(toNormalizedSliderPosition: 0)
        sleep(20)
        shot("screen-camera-small")
    }
}
