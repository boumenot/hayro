use crate::FontFlags;
use hayro_syntax::object::dict::keys::*;
use hayro_syntax::object::dict::names::TYPE0;
use hayro_syntax::object::{Array, Dict, Name};
use kurbo::Rect;

/// The properties that a font dictionary and its font descriptor declare.
#[derive(Clone, Debug)]
pub struct FontProperties<'a> {
    dict: Dict<'a>,
    descriptor: Option<Dict<'a>>,
}

impl<'a> FontProperties<'a> {
    /// Return the font dictionary.
    pub fn dict(&self) -> &Dict<'a> {
        &self.dict
    }

    /// Return the font descriptor, which a composite font has in its descendant font.
    pub fn descriptor(&self) -> Option<&Dict<'a>> {
        self.descriptor.as_ref()
    }

    /// Return the `BaseFont` name, including any subset prefix.
    pub fn base_font(&self) -> Option<Name<'a>> {
        self.dict.get::<Name<'a>>(BASE_FONT)
    }

    /// Return the `Flags` of the font descriptor, including reserved bits.
    pub fn flags(&self) -> Option<FontFlags> {
        self.descriptor()?
            .get::<u32>(FLAGS)
            .map(FontFlags::from_bits_retain)
    }

    /// Return the `FontWeight` of the font descriptor.
    pub fn weight(&self) -> Option<f32> {
        self.descriptor()?.get::<f32>(FONT_WEIGHT)
    }

    /// Return the `ItalicAngle` of the font descriptor, in degrees counterclockwise from vertical.
    pub fn italic_angle(&self) -> Option<f32> {
        self.descriptor()?.get::<f32>(ITALIC_ANGLE)
    }

    /// Return the `Ascent` of the font descriptor.
    pub fn ascent(&self) -> Option<f32> {
        self.descriptor()?.get::<f32>(ASCENT)
    }

    /// Return the `Descent` of the font descriptor, which is usually negative.
    pub fn descent(&self) -> Option<f32> {
        self.descriptor()?.get::<f32>(DESCENT)
    }

    /// Return the `CapHeight` of the font descriptor.
    pub fn cap_height(&self) -> Option<f32> {
        self.descriptor()?.get::<f32>(CAP_HEIGHT)
    }

    /// Return the `StemV` of the font descriptor.
    pub fn stem_v(&self) -> Option<f32> {
        self.descriptor()?.get::<f32>(STEM_V)
    }

    /// Return the `FontBBox` of the font descriptor.
    pub fn bbox(&self) -> Option<Rect> {
        self.descriptor()?
            .get::<hayro_syntax::object::Rect>(FONT_BBOX)
            .map(|bbox| Rect::new(bbox.x0, bbox.y0, bbox.x1, bbox.y1))
    }

    pub(crate) fn new(dict: Dict<'a>) -> Self {
        let descriptor = if dict.get::<Name<'_>>(SUBTYPE).as_deref() == Some(TYPE0) {
            dict.get::<Array<'_>>(DESCENDANT_FONTS)
                .and_then(|fonts| fonts.iter::<Dict<'_>>().next())
                .and_then(|descendant| descendant.get::<Dict<'_>>(FONT_DESC))
        } else {
            dict.get::<Dict<'_>>(FONT_DESC)
        };

        Self { dict, descriptor }
    }
}
